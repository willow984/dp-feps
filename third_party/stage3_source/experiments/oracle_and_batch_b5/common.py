"""Shared plumbing for the two B5 phase controllers."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from experiments.dynamic_carrier_b3.carrier_layout import audit_layout
from experiments.dynamic_carrier_b3.state_transport import transport_tensor

from .config import B5Config, PROJECTED_OBJECTS


def append_csv(path: Path, row: Dict[str, Any], fields: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})


def append_jsonl(path: Path, row: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def public_seed(root, boundary, object_index, label) -> int:
    """Stable SHA256 seed derivation; mirrors B4.2 controller.public_seed."""
    payload = (
        f"dpgrape-b5|root={int(root)}|boundary={int(boundary)}|"
        f"object={int(object_index)}|{label}"
    ).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2 ** 63 - 1)


def tensor_sha(*values) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.detach().cpu().contiguous().float().numpy().tobytes())
    return digest.hexdigest()


def batch_identity(inputs) -> str:
    """Content hash of one physical batch, used by the data-order isolation test."""
    digest = hashlib.sha256()
    for name in sorted(inputs):
        value = inputs[name]
        if not torch.is_tensor(value):
            continue
        contiguous = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(tuple(contiguous.shape)).encode("ascii") + b"\0")
        digest.update(str(contiguous.dtype).encode("ascii") + b"\0")
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()


class BufferedBatchIterator:
    """``enumerate(epoch_iterator)`` with bounded look-ahead.

    ``peek(k)`` pulls k items into an internal buffer and returns them without
    consuming them, so the sequence training later observes through ``__next__``
    is bit-identical to the unbuffered sequence.  This is what lets the oracle
    estimation pass see "the next logical batch" without advancing the dataloader
    from training's point of view.
    """

    def __init__(self, base):
        self._base = iter(base)
        self._buffer = deque()
        self.consumed = 0
        self.exhausted = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._buffer:
            item = self._buffer.popleft()
        else:
            item = next(self._base)
        self.consumed += 1
        return item

    def peek(self, count: int):
        """Return the next ``count`` items without consuming them.

        Returns fewer items (possibly none) when the underlying iterator runs out.
        """
        while len(self._buffer) < count:
            try:
                self._buffer.append(next(self._base))
            except StopIteration:
                self.exhausted = True
                break
        return list(self._buffer)[:count]

    def close(self):
        closer = getattr(self._base, "close", None)
        if callable(closer):
            closer()


@dataclass
class TrainContext:
    """Everything a B5 controller needs from the trainer at a hook point."""
    model: Any
    optimizer: Any
    loss_fn: Any                        # (model, inputs) -> loss tensor
    accumulation: int
    step_iterator: Optional[Any] = None
    train_dataloader: Optional[Any] = None
    generators: Dict[str, Any] = field(default_factory=dict)


STEP_FIELDS = [
    "run_id", "step", "boundary", "refresh", "snapshot", "loss",
    "executed_rank", "carrier_coordinates", "noisy_carrier_norm", "applied_update_norm",
    "clean_global_norm", "noise_count", "accountant_steps", "accountant_sample_rate",
    "status", "step_wall_seconds", "run_wall_seconds",
    "peak_allocated_bytes", "peak_reserved_bytes",
]


class PhaseControllerBase:
    """Event accounting, step logging and finalisation shared by phase O and D."""

    def __init__(self, config: B5Config, model, optimizer, manifest):
        config.validate()
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.original = optimizer.original_optimizer
        self.manifest = list(manifest)
        self.layout = audit_layout(self.manifest)
        self.entries = [
            (group, parameter, self.original.state[parameter])
            for group in self.original.param_groups if "rank" in group
            for parameter in group["params"]
        ]
        if self.layout["projected_objects"] != PROJECTED_OBJECTS or len(self.entries) != PROJECTED_OBJECTS:
            raise RuntimeError(
                f"B5 requires exactly {PROJECTED_OBJECTS} projected matrices, "
                f"got layout={self.layout['projected_objects']} entries={len(self.entries)}"
            )
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.step_path = self.output_dir / "step_metrics.csv"
        self.event_path = self.output_dir / "controller_events.jsonl"
        self.summary_path = self.output_dir / "controller_summary.json"
        self.start_time = self.last_time = time.time()
        self.last_step = 0
        self.status = "RUNNING"
        self.stop_requested = False
        self.current_bases: Optional[List[torch.Tensor]] = None
        self.refresh_count = 0
        self.vmean_transitions = 0
        self.momentum_resets = 0
        self.consumed_batch_ids: List[str] = []
        self.pending_refresh_record = None
        self.observed_sample_rates = set()
        append_jsonl(self.event_path, {
            "record_type": "initialized",
            **config.summary(),
            "clean_gradient_vector_persisted": False,
            "extra_gaussian_mechanisms": 0,
            "extra_private_queries": 0,
        })

    # ---- carrier installation -----------------------------------------
    def install_bases(self, bases: List[torch.Tensor], *, label: str):
        """VMEAN-transport the projected Adam state and install a new carrier.

        Mirrors B4.2 controller._transport_and_configure: force_all_new=True means
        exp_avg is zeroed and exp_avg_sq/max_exp_avg_sq take the old rank-axis mean.
        """
        if len(bases) != PROJECTED_OBJECTS:
            raise RuntimeError("B5 carrier install needs one basis per projected object")
        new_rank = int(bases[0].shape[1])
        old_rank = int(self.entries[0][0]["rank"])
        transported = 0
        reset_moments = 0
        for (group, parameter, state), basis in zip(self.entries, bases):
            if any(value is not None for value in (parameter.grad, parameter.proj_grad, parameter.summed_grad)):
                raise RuntimeError("B5 carrier switch encountered uncleared gradients")
            for state_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if state_key in state:
                    state[state_key], audit = transport_tensor(
                        state[state_key], range(old_rank), range(new_rank),
                        state_key=state_key, force_all_new=True, rank_axis=-1,
                    )
                    transported += 1
                    if state_key == "exp_avg" and audit.new_m_zero:
                        reset_moments += 1
            state["projector"].configure_fixed_basis(basis.float())
            group["rank"] = new_rank
        self.current_bases = [basis.detach().float().cpu().contiguous() for basis in bases]
        self.refresh_count += 1
        if transported:
            self.vmean_transitions += 1
            self.momentum_resets += 1
        # Backward hooks capture projector objects by value; rebuild them so the
        # per-sample hook projects onto the new carrier (same fix as B4.1/B4.2).
        self.model.update_projectors(self.optimizer)
        self.model.remove_hooks(keep_ddp_hooks=True)
        self.model.add_hooks()
        return {
            "label": label, "old_rank": old_rank, "new_rank": new_rank,
            "state_tensors_transported": transported,
            "objects_with_momentum_reset": reset_moments,
        }

    # ---- capture switches ---------------------------------------------
    def should_capture(self, next_step: int) -> bool:
        interval = self.config.snapshot_every
        return bool(interval) and int(next_step) % interval == 0

    def should_capture_clean(self, next_step: int) -> bool:
        return bool(self.config.clean_diagnostic)

    # ---- per-step accounting ------------------------------------------
    def _audit_privacy(self, step, privacy_engine):
        history = privacy_engine.accountant.history
        accountant = sum(int(count) for _, _, count in history)
        noise = int(self.optimizer.noise_injection_count)
        if accountant != step or noise != step:
            raise RuntimeError(
                f"B5 privacy mismatch: step={step}, noise={noise}, accountant={accountant}"
            )
        for _, sample_rate, _ in history:
            self.observed_sample_rates.add(round(float(sample_rate), 12))
        return accountant, noise

    def _log_step(self, *, step, loss, refresh, snapshot, boundary, clean_global_norm):
        now = time.time()
        executed_rank = int(self.entries[0][0]["rank"])
        append_csv(self.step_path, {
            "run_id": self.config.run_id, "step": step, "boundary": boundary,
            "refresh": refresh, "snapshot": snapshot, "loss": loss,
            "executed_rank": executed_rank,
            "carrier_coordinates": executed_rank * self.layout["coordinates_per_direction"],
            "noisy_carrier_norm": float(self.original.last_noisy_projected_grad_l2 or 0.0),
            "applied_update_norm": float(self.original.last_projected_parameter_update_l2 or 0.0),
            "clean_global_norm": "" if clean_global_norm is None else clean_global_norm,
            "noise_count": int(self.optimizer.noise_injection_count),
            "accountant_steps": step,
            "accountant_sample_rate": float(self.optimizer.accountant_sample_rate),
            "status": self.status,
            "step_wall_seconds": now - self.last_time,
            "run_wall_seconds": now - self.start_time,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }, STEP_FIELDS)
        self.last_time = now

    def base_summary(self, privacy_engine):
        accountant = sum(int(count) for _, _, count in privacy_engine.accountant.history)
        noise = int(self.optimizer.noise_injection_count)
        if accountant != noise or accountant != self.last_step:
            raise RuntimeError(
                f"B5 final privacy counts disagree: steps={self.last_step}, "
                f"noise={noise}, accountant={accountant}"
            )
        if self.status == "RUNNING":
            self.status = "COMPLETE" if self.last_step == self.config.max_steps else "STOPPED_EARLY"
        expected_rate = self.config.accountant_sample_rate
        observed = sorted(self.observed_sample_rates)
        rate_ok = len(observed) == 1 and abs(observed[0] - expected_rate) < 1e-12
        return {
            **self.config.summary(),
            "status": self.status,
            "logical_steps": self.last_step,
            "noise_injections": noise,
            "accountant_steps": accountant,
            "update_noise_accountant_consistent": bool(
                self.last_step == noise == accountant
            ),
            # New requirement N1: verify the accountant really used q = B / 1024.
            "observed_accountant_sample_rates": observed,
            "expected_accountant_sample_rate": expected_rate,
            "accountant_sample_rate_matches_B_over_1024": bool(rate_ok),
            "refresh_count": self.refresh_count,
            "vmean_transitions": self.vmean_transitions,
            "momentum_reset_events": self.momentum_resets,
            "extra_private_queries": 0,
            "extra_gaussian_mechanisms": 0,
            "wall_seconds": time.time() - self.start_time,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "privacy_history": [list(entry) for entry in privacy_engine.accountant.history],
            "consumed_physical_batches": len(self.consumed_batch_ids),
            "consumed_batch_order_sha256": hashlib.sha256(
                "".join(self.consumed_batch_ids).encode("ascii")
            ).hexdigest() if self.consumed_batch_ids else "",
        }

    def write_summary(self, summary):
        self.summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
        )
        return summary
