"""Phase O controller: oracle / random carrier refresh with VMEAN state migration.

Refreshes happen at the START of a logical step, not at the end of the previous one.
That is required, not cosmetic: with accumulation 16 the boundary at step 80 is exactly
an epoch boundary (1280 physical batches = 5 full epochs), and with the 8-step cadence
step 16/32/... are too.  Peeking ahead at the end of the previous step would hit an
exhausted epoch iterator; peeking at the start of the next step is always inside a live
iterator, and because 256 % accumulation == 0 there are always >= accumulation batches left.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from typing import List, Optional

import torch

from experiments.private_adam_basis_b4.recovery import public_orthonormal_basis

from .common import (
    PhaseControllerBase, append_csv, append_jsonl, batch_identity, public_seed,
    tensor_sha,
)
from .config import B5Config
from .oracle_directions import (
    OracleEstimator, capture_ratio, carrier_dimension, subspace_overlap,
)

SPECTRUM_FIELDS_BASE = [
    "run_id", "boundary", "step", "object_index", "parameter_name", "side",
    "carrier_dimension", "nonrank_dimension", "total_energy",
    "oracle_capture_ratio", "random_capture_ratio", "k90", "k95", "k99",
    "orthogonality_error",
]
DRIFT_FIELDS = [
    "run_id", "boundary", "step", "object_index", "parameter_name",
    "overlap_with_previous_oracle",
]
BOUNDARY_FIELDS = [
    "run_id", "boundary", "step", "direction_source", "rank",
    "oracle_global_capture_ratio", "random_global_capture_ratio",
    "capture_ratio_gap", "mean_subspace_overlap_with_previous",
    "mean_k90", "mean_k95", "mean_k99", "total_clean_energy",
    "state_tensors_transported", "objects_with_momentum_reset",
    "rng_all_unconsumed", "parameters_unchanged", "optimizer_state_unchanged",
    "estimation_seconds", "boundary_seconds",
]


class OracleRefreshController(PhaseControllerBase):
    def __init__(self, config: B5Config, model, optimizer, manifest):
        super().__init__(config, model, optimizer, manifest)
        if not config.is_phase_o:
            raise RuntimeError("OracleRefreshController only serves phase O")
        self.estimator = OracleEstimator(
            manifest=self.manifest, entries=self.entries, rank=config.rank,
            spectrum_length=config.spectrum_length,
            full_parameter_signature=config.full_parameter_signature,
        )
        self.spectrum_fields = SPECTRUM_FIELDS_BASE + [
            f"s{index + 1}" for index in range(config.spectrum_length)
        ]
        self.spectra_path = self.output_dir / "oracle_spectra.csv"
        self.drift_path = self.output_dir / "subspace_drift.csv"
        self.boundary_path = self.output_dir / "boundary_summary.csv"
        self.previous_oracle_bases: Optional[List[torch.Tensor]] = None
        self.boundaries_done = 0
        self.order_digest = hashlib.sha256()
        self.batch_count = 0
        self.first_batch_ids: List[str] = []
        self.pending_boundary = None

    # ---- data-order audit ---------------------------------------------
    def note_batch(self, inputs):
        """Running hash of every physical batch training actually consumes.

        The oracle isolation test compares this digest between the oracle-on and
        oracle-off runs; identical digests prove the estimation pass did not move
        the dataloader as far as training is concerned.
        """
        identity = batch_identity(inputs)
        self.order_digest.update(bytes.fromhex(identity))
        self.batch_count += 1
        if len(self.first_batch_ids) < 32:
            self.first_batch_ids.append(identity)

    # ---- bases ---------------------------------------------------------
    def _random_bases(self, boundary: int) -> List[torch.Tensor]:
        """Public seed-derived orthonormal carriers -- R1's directions."""
        return [
            public_orthonormal_basis(
                carrier_dimension(record["shape"], side), self.config.rank,
                public_seed(self.config.projector_seed, boundary, index, "randref16"),
            ).float()
            for index, (record, side) in enumerate(zip(self.manifest, self.estimator.sides))
        ]

    # ---- the refresh hook ----------------------------------------------
    def is_boundary(self, global_step: int) -> bool:
        every = self.config.refresh_every
        return bool(every) and int(global_step) % every == 0 and int(global_step) < self.config.max_steps

    def maybe_refresh(self, *, global_step, first_inputs, context) -> bool:
        if not self.is_boundary(global_step):
            return False
        started = time.time()
        boundary = int(global_step)
        needed = context.accumulation - 1
        peeked = context.step_iterator.peek(needed) if needed else []
        if len(peeked) != needed:
            raise RuntimeError(
                f"B5 boundary {boundary}: only {len(peeked)}/{needed} look-ahead batches available"
            )
        batches = [first_inputs] + [item[1] for item in peeked]

        random_bases = self._random_bases(boundary)
        estimation_seconds = 0.0
        audit = {"rng_all_unconsumed": "", "parameters_unchanged": "", "optimizer_state_unchanged": ""}
        directions = None
        random_captures = [None] * len(self.manifest)

        if self.config.direction_source == "oracle":
            estimate_started = time.time()
            directions, audit, extras = self.estimator.estimate(
                model=context.model, optimizer=context.optimizer, batches=batches,
                loss_fn=context.loss_fn, generators=context.generators,
            )
            gradients = extras["gradients"]
            # Requirement D4: the "random carrier capture ratio" diagnostic is computed
            # HERE, inside an oracle run, using R1's public seeds.  Doing it inside R1
            # would make R1 read a clean gradient and lose its DP-valid status.
            random_captures = [
                capture_ratio(gradient, basis, side)
                for gradient, basis, side in zip(gradients, random_bases, self.estimator.sides)
            ]
            del gradients, extras
            estimation_seconds = time.time() - estimate_started
            new_bases = [item.basis for item in directions]
        else:
            new_bases = random_bases

        install = self.install_bases(new_bases, label=f"boundary_{boundary}")

        drift_values = []
        if directions is not None:
            if self.previous_oracle_bases is not None:
                drift_values = [
                    subspace_overlap(previous, item.basis)
                    for previous, item in zip(self.previous_oracle_bases, directions)
                ]
                for item, overlap in zip(directions, drift_values):
                    append_csv(self.drift_path, {
                        "run_id": self.config.run_id, "boundary": boundary, "step": boundary,
                        "object_index": item.object_index, "parameter_name": item.parameter_name,
                        "overlap_with_previous_oracle": overlap,
                    }, DRIFT_FIELDS)
            self.previous_oracle_bases = [item.basis.clone() for item in directions]
            for item, random_capture in zip(directions, random_captures):
                row = {
                    "run_id": self.config.run_id, "boundary": boundary, "step": boundary,
                    "object_index": item.object_index, "parameter_name": item.parameter_name,
                    "side": item.side, "carrier_dimension": item.carrier_dimension,
                    "nonrank_dimension": item.nonrank_dimension,
                    "total_energy": item.total_energy,
                    "oracle_capture_ratio": item.capture_ratio,
                    "random_capture_ratio": random_capture,
                    "k90": item.k90, "k95": item.k95, "k99": item.k99,
                    "orthogonality_error": item.orthogonality_error,
                }
                spectrum = item.singular_values.tolist()
                for index in range(self.config.spectrum_length):
                    row[f"s{index + 1}"] = spectrum[index] if index < len(spectrum) else ""
                append_csv(self.spectra_path, row, self.spectrum_fields)

        total_energy = sum(item.total_energy for item in directions) if directions else 0.0
        oracle_global = (
            sum(item.capture_ratio * item.total_energy for item in directions) / total_energy
            if directions and total_energy > 0 else ""
        )
        random_global = (
            sum(ratio * item.total_energy for ratio, item in zip(random_captures, directions)) / total_energy
            if directions and total_energy > 0 else ""
        )
        append_csv(self.boundary_path, {
            "run_id": self.config.run_id, "boundary": boundary, "step": boundary,
            "direction_source": self.config.direction_source, "rank": self.config.rank,
            "oracle_global_capture_ratio": oracle_global,
            "random_global_capture_ratio": random_global,
            "capture_ratio_gap": (oracle_global - random_global)
            if isinstance(oracle_global, float) and isinstance(random_global, float) else "",
            "mean_subspace_overlap_with_previous": statistics.fmean(drift_values) if drift_values else "",
            "mean_k90": statistics.fmean([item.k90 for item in directions]) if directions else "",
            "mean_k95": statistics.fmean([item.k95 for item in directions]) if directions else "",
            "mean_k99": statistics.fmean([item.k99 for item in directions]) if directions else "",
            "total_clean_energy": total_energy if directions else "",
            "state_tensors_transported": install["state_tensors_transported"],
            "objects_with_momentum_reset": install["objects_with_momentum_reset"],
            "rng_all_unconsumed": audit.get("rng_all_unconsumed", ""),
            "parameters_unchanged": audit.get("parameters_unchanged", ""),
            "optimizer_state_unchanged": audit.get("optimizer_state_unchanged", ""),
            "estimation_seconds": estimation_seconds,
            "boundary_seconds": time.time() - started,
        }, BOUNDARY_FIELDS)
        append_jsonl(self.event_path, {
            "record_type": "boundary_refresh", "boundary": boundary,
            "direction_source": self.config.direction_source,
            "basis_sha256": tensor_sha(*new_bases[:1]),
            "install": install, "isolation_audit": audit,
            "clean_gradient_vector_persisted": False,
        })
        self.boundaries_done += 1
        self.pending_boundary = boundary
        return True

    # ---- per-step -------------------------------------------------------
    def on_step(self, *, step, loss, scheduler, privacy_engine, context=None) -> bool:
        step = int(step)
        if step != self.last_step + 1:
            raise RuntimeError(f"B5 non-contiguous step {self.last_step}->{step}")
        self.last_step = step
        self._audit_privacy(step, privacy_engine)
        update = float(self.original.last_projected_parameter_update_l2 or 0.0)
        if not torch.isfinite(torch.tensor(update)) or not torch.isfinite(torch.tensor(float(loss))):
            self.status, self.stop_requested = "NON_FINITE_STOP", True
        boundary = self.pending_boundary if self.pending_boundary is not None else ""
        self._log_step(step=step, loss=loss, refresh=self.pending_boundary is not None,
                       snapshot=False, boundary=boundary, clean_global_norm=None)
        self.pending_boundary = None
        return self.stop_requested

    def finalize(self, privacy_engine, context=None):
        summary = self.base_summary(privacy_engine)
        summary.update({
            "phase": "O",
            "boundaries": self.boundaries_done,
            "consumed_physical_batches": self.batch_count,
            "consumed_batch_order_sha256": self.order_digest.hexdigest(),
            "first_batch_ids": self.first_batch_ids,
            "clean_gradient_vector_persisted": False,
            # Requirement N2: O2 zeroes exp_avg at every 8-step boundary.
            "momentum_reset_warning": (
                f"exp_avg was zeroed by VMEAN at {self.momentum_resets} refresh boundaries; "
                "an O2-vs-O1 comparison confounds direction freshness with momentum loss"
            ),
        })
        return self.write_summary(summary)
