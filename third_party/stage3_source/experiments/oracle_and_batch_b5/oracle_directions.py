"""Oracle (clean-gradient) direction estimation for experiment B5.

PRIVACY: every use of this module makes its run ``PRIVACY_INVALID_DIAGNOSTIC``.
It reads the un-noised mean gradient.  Only scalars and spectra leave the module --
never a clean gradient vector (document section 6.4 whitelist).

Isolation contract (document section 3.2, tests in tests/test_oracle.py):
  * model parameters, optimizer state, scheduler and dataloader position unchanged;
  * no training / noise / projector RNG consumed;
  * evaluation runs in ``model.eval()`` with per-sample hooks disabled.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


def side_for_shape(shape, proj_type: str = "std") -> str:
    """The single deterministic rule used by RandProjectorDP.generate,
    DPOptimizerRandomProj.add_noise and _capture_b42_postnoise_preadam."""
    rows, cols = int(shape[0]), int(shape[1])
    if proj_type == "std":
        return "right" if rows >= cols else "left"
    if proj_type == "reverse_std":
        return "left" if rows >= cols else "right"
    if proj_type in {"left", "right"}:
        return proj_type
    raise RuntimeError(f"B5 requires a one-sided projector, got {proj_type!r}")


def carrier_dimension(shape, side: str) -> int:
    return int(shape[1]) if side == "right" else int(shape[0])


def nonrank_dimension(shape, side: str) -> int:
    return int(shape[0]) if side == "right" else int(shape[1])


def capture_ratio(gradient: torch.Tensor, basis: torch.Tensor, side: str) -> float:
    """Fraction of ||G||_F^2 retained by projecting onto ``basis``."""
    matrix = gradient.detach().double()
    frame = basis.detach().double().to(matrix.device)
    total = float(torch.sum(matrix ** 2))
    if total <= 0.0:
        return 0.0
    captured = matrix @ frame if side == "right" else frame.t() @ matrix
    return float(torch.sum(captured ** 2) / total)


def subspace_overlap(first: torch.Tensor, second: torch.Tensor) -> float:
    """||A^T B||_F^2 / k for two orthonormal frames with the same k."""
    a = first.detach().double()
    b = second.detach().double().to(a.device)
    if a.shape[1] != b.shape[1]:
        raise ValueError("B5 subspace overlap needs equal ranks")
    return float(torch.sum((a.t() @ b) ** 2) / a.shape[1])


def spectral_rank(singular_values: torch.Tensor, target: float) -> int:
    """Smallest k whose squared-singular-value energy reaches ``target``."""
    energy = singular_values.double() ** 2
    total = float(energy.sum())
    if total <= 0.0:
        return 0
    cumulative = torch.cumsum(energy, 0) / total
    return int(torch.searchsorted(cumulative, torch.tensor(target, dtype=cumulative.dtype)).item()) + 1


@dataclass
class ObjectDirections:
    object_index: int
    parameter_name: str
    side: str
    parameter_shape: tuple
    carrier_dimension: int
    nonrank_dimension: int
    basis: torch.Tensor              # (carrier_dimension, rank), orthonormal, float32 CPU
    singular_values: torch.Tensor    # top spectrum_length values, float64 CPU
    total_energy: float              # ||G||_F^2 of the clean mean gradient
    capture_ratio: float             # energy captured by this rank-k oracle basis
    k90: int
    k95: int
    k99: int
    orthogonality_error: float


class RngGuard:
    """Snapshot / restore every RNG stream the training path depends on."""

    STREAM_NAMES = ("python", "numpy", "torch_cpu", "torch_cuda", "noise", "projector")

    def __init__(self, generators: Optional[Dict[str, object]] = None):
        self.generators = dict(generators or {})
        self.before = None

    def capture(self):
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": [value.clone() for value in torch.cuda.get_rng_state_all()],
        }
        for name, generator in self.generators.items():
            state[name] = generator.get_state().clone()
        return state

    def __enter__(self):
        self.before = self.capture()
        return self

    def restore(self):
        random.setstate(self.before["python"])
        np.random.set_state(self.before["numpy"])
        torch.set_rng_state(self.before["torch_cpu"])
        torch.cuda.set_rng_state_all([value.clone() for value in self.before["torch_cuda"]])
        for name, generator in self.generators.items():
            generator.set_state(self.before[name].clone())

    def compare(self):
        """Which streams were consumed *before* the restore (all should be clean)."""
        after = self.capture()
        report = {}
        report["python"] = after["python"] == self.before["python"]
        report["numpy"] = bool(
            after["numpy"][0] == self.before["numpy"][0]
            and np.array_equal(after["numpy"][1], self.before["numpy"][1])
            and after["numpy"][2:] == self.before["numpy"][2:]
        )
        report["torch_cpu"] = bool(torch.equal(after["torch_cpu"], self.before["torch_cpu"]))
        report["torch_cuda"] = bool(
            len(after["torch_cuda"]) == len(self.before["torch_cuda"])
            and all(torch.equal(x, y) for x, y in zip(after["torch_cuda"], self.before["torch_cuda"]))
        )
        for name in self.generators:
            report[name] = bool(torch.equal(after[name], self.before[name]))
        return report


def parameter_fingerprint(entries, full: bool = False):
    """Cheap-by-default fingerprint of the projected parameters."""
    total_sum = 0.0
    total_l2 = 0.0
    digest = None
    if full:
        import hashlib
        digest = hashlib.sha256()
    for _, parameter, _ in entries:
        value = parameter.detach()
        total_sum += float(value.float().sum())
        total_l2 += float(torch.sum(value.float() ** 2))
        if digest is not None:
            digest.update(value.cpu().contiguous().numpy().tobytes())
    return {
        "parameter_sum": total_sum,
        "parameter_l2": math.sqrt(max(total_l2, 0.0)),
        "parameter_sha256": digest.hexdigest() if digest is not None else "",
    }


def optimizer_state_fingerprint(entries):
    total = 0.0
    tensors = 0
    for _, _, state in entries:
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in state:
                total += float(torch.sum(state[key].float() ** 2))
                tensors += 1
    return {"optimizer_state_l2": math.sqrt(max(total, 0.0)), "optimizer_state_tensors": tensors}


class OracleEstimator:
    """Computes the clean mean gradient of one logical batch and its top directions."""

    def __init__(self, *, manifest, entries, rank: int, spectrum_length: int = 32,
                 full_parameter_signature: bool = False):
        self.manifest = list(manifest)
        self.entries = list(entries)
        self.rank = int(rank)
        self.spectrum_length = int(spectrum_length)
        self.full_parameter_signature = bool(full_parameter_signature)
        if len(self.manifest) != len(self.entries):
            raise RuntimeError("B5 oracle manifest/entry mismatch")
        self.sides = [side_for_shape(record["shape"]) for record in self.manifest]

    # -- the clean pass -------------------------------------------------
    def clean_mean_gradients(self, *, model, optimizer, batches, loss_fn, generators=None):
        """Return the 72 clean mean-gradient matrices plus an isolation audit.

        ``batches`` are the physical micro-batches of exactly one logical batch.
        The returned tensors stay on device and are meant to be consumed and dropped
        by the caller; they are never persisted.
        """
        if not batches:
            raise RuntimeError("B5 oracle estimation received no micro-batches")
        for _, parameter, _ in self.entries:
            if any(value is not None for value in
                   (parameter.grad, parameter.grad_sample, parameter.proj_grad, parameter.summed_grad)):
                raise RuntimeError("B5 oracle pass requires a fully cleared gradient state")

        guard = RngGuard(generators)
        guard.before = guard.capture()
        before_parameters = parameter_fingerprint(self.entries, self.full_parameter_signature)
        before_state = optimizer_state_fingerprint(self.entries)

        was_training = bool(model.training)
        hooks_were_enabled = bool(getattr(model, "hooks_enabled", False))
        model.eval()
        model.disable_hooks()
        dropout_modules = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
        dropout_off = all(not m.training for m in dropout_modules)
        divisor = float(len(batches))
        try:
            for inputs in batches:
                loss = loss_fn(model, inputs)
                (loss / divisor).backward()
            gradients = []
            for index, (_, parameter, _) in enumerate(self.entries):
                if parameter.grad is None:
                    raise RuntimeError(
                        f"B5 oracle pass produced no gradient for object {index}"
                    )
                gradients.append(parameter.grad.detach().clone())
        finally:
            for parameter in model.parameters():
                parameter.grad = None
            for _, parameter, _ in self.entries:
                parameter.grad = None
                parameter.grad_sample = None
                parameter.proj_grad = None
                parameter.summed_grad = None
            if hooks_were_enabled:
                model.enable_hooks()
            if was_training:
                model.train()

        rng_report = guard.compare()
        guard.restore()
        after_parameters = parameter_fingerprint(self.entries, self.full_parameter_signature)
        after_state = optimizer_state_fingerprint(self.entries)
        audit = {
            "micro_batches": len(batches),
            "eval_mode_used": True,
            "dropout_modules": len(dropout_modules),
            "dropout_all_off_during_pass": dropout_off,
            "hooks_disabled_during_pass": True,
            "rng_streams_unconsumed": rng_report,
            "rng_all_unconsumed": all(rng_report.values()),
            "parameters_unchanged": before_parameters == after_parameters,
            "optimizer_state_unchanged": before_state == after_state,
            "parameter_fingerprint_before": before_parameters,
            "parameter_fingerprint_after": after_parameters,
            "clean_gradient_vector_persisted": False,
        }
        if not audit["rng_all_unconsumed"]:
            raise RuntimeError(f"B5 oracle pass consumed an RNG stream: {rng_report}")
        if not audit["parameters_unchanged"]:
            raise RuntimeError("B5 oracle pass changed model parameters")
        if not audit["optimizer_state_unchanged"]:
            raise RuntimeError("B5 oracle pass changed optimizer state")
        if not dropout_off:
            raise RuntimeError("B5 oracle pass left dropout active")
        return gradients, audit

    # -- direction extraction ------------------------------------------
    def directions_from_gradients(self, gradients: Sequence[torch.Tensor], rank: Optional[int] = None):
        """Per-object top directions of the clean mean gradient, oriented by the manifest side.

        Implemented as a float64 eigendecomposition of the carrier-side Gram
        (G^T G for a right-side object, G G^T for a left-side one) rather than a float32
        SVD of G.  The carrier dimension is only 768 for every RoBERTa-base object, so the
        Gram is small and cheap in float64, while a float32 SVD of a 3072x768 gradient
        returns singular vectors whose mutual orthogonality is only ~5e-4 -- far too loose
        for ``configure_fixed_basis`` and for the capture-ratio arithmetic.
        """
        target_rank = int(rank or self.rank)
        results = []
        for index, (record, side, gradient) in enumerate(zip(self.manifest, self.sides, gradients)):
            shape = tuple(int(value) for value in record["shape"])
            if tuple(gradient.shape) != shape:
                raise RuntimeError(
                    f"B5 oracle gradient shape {tuple(gradient.shape)} != manifest {shape} "
                    f"for {record['parameter_name']}"
                )
            matrix = gradient.detach().to(torch.float64)
            gram = matrix.t() @ matrix if side == "right" else matrix @ matrix.t()
            gram = 0.5 * (gram + gram.t())
            eigenvalues, eigenvectors = torch.linalg.eigh(gram)
            order = torch.argsort(eigenvalues, descending=True)
            eigenvalues = torch.clamp(eigenvalues[order], min=0.0)
            singular = torch.sqrt(eigenvalues)
            frame = eigenvectors[:, order][:, :target_rank]
            frame = frame.contiguous().float().cpu()
            expected = (carrier_dimension(shape, side), target_rank)
            if tuple(frame.shape) != expected:
                raise RuntimeError(
                    f"B5 oracle basis shape {tuple(frame.shape)} != expected {expected}"
                )
            identity = torch.eye(target_rank, dtype=torch.float64)
            orth_error = float(torch.max(torch.abs(frame.double().t() @ frame.double() - identity)))
            if orth_error >= 1e-5:
                raise RuntimeError(f"B5 oracle basis is not orthonormal: max error={orth_error}")
            full_spectrum = singular.detach().double().cpu()
            spectrum = full_spectrum[: self.spectrum_length].contiguous()
            results.append(ObjectDirections(
                object_index=index,
                parameter_name=str(record["parameter_name"]),
                side=side,
                parameter_shape=shape,
                carrier_dimension=carrier_dimension(shape, side),
                nonrank_dimension=nonrank_dimension(shape, side),
                basis=frame,
                singular_values=spectrum,
                total_energy=float(torch.sum(matrix.double() ** 2)),
                capture_ratio=capture_ratio(matrix, frame, side),
                k90=spectral_rank(full_spectrum, 0.90),
                k95=spectral_rank(full_spectrum, 0.95),
                k99=spectral_rank(full_spectrum, 0.99),
                orthogonality_error=orth_error,
            ))
        return results

    def estimate(self, *, model, optimizer, batches, loss_fn, generators=None, rank=None):
        gradients, audit = self.clean_mean_gradients(
            model=model, optimizer=optimizer, batches=batches,
            loss_fn=loss_fn, generators=generators,
        )
        try:
            directions = self.directions_from_gradients(gradients, rank=rank)
            extras = {"gradients": gradients}
            return directions, audit, extras
        except Exception:
            del gradients
            raise
