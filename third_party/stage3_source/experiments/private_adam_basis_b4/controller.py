from __future__ import annotations

import csv
import hashlib
import json
import statistics
import time
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import torch

from experiments.dynamic_carrier_b3.carrier_layout import audit_layout
from experiments.dynamic_carrier_b3.state_transport import transport_tensor

from .config import B4Config
from .factors import CompressedUpdate, compress_raw_factor
from .recovery import (
    choose_shared_rank,
    orthogonal_public_residual,
    public_orthonormal_basis,
    recover_one_sided_history,
)


STEP_FIELDS = [
    "step", "stage", "projector_block", "main_rank", "residual_rank",
    "executed_rank", "carrier_coordinates", "loss", "noisy_carrier_norm",
    "applied_projected_update_norm", "learning_rate", "noise_count",
    "accountant_steps", "step_wall_seconds", "run_wall_seconds",
    "peak_allocated_bytes", "peak_reserved_bytes", "snapshot",
    "direction_refresh", "transition", "status",
]

SNAPSHOT_FIELDS = [
    "stage", "step", "object_index", "parameter_name", "side", "original_rank",
    "retained_rank", "relative_frobenius_error", "left_shape", "right_shape",
    "singular_values", "factor_sha256",
]

STAGE_FIELDS = [
    "stage", "end_step", "snapshot_count", "r_available", "k95", "k98", "k99",
    "selected_main_rank", "residual_rank", "next_executed_rank", "flatness_ratio",
    "coverage_at_selected", "max_factor_error", "mean_factor_error",
    "max_orthogonality_error", "max_residual_cross_error", "finite_positive_objects",
    "old_main_overlap", "old_residual_overlap", "residual_entry_fraction",
    "recovery_seconds", "transition_seconds", "gate_pass", "gate_reasons",
    "terminal_diagnostic",
]

TRANSITION_FIELDS = [
    "boundary", "old_rank", "new_rank", "old_update_median20", "new_first_update",
    "ratio", "old_loss", "new_loss", "vmean_correct", "status",
]


def _append_csv(path: Path, row: Dict[str, object], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})


def _append_jsonl(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def _tensor_sha256(*values: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _public_seed(root: int, stage: int, object_index: int, label: str) -> int:
    payload = f"dpgrape-b4|root={root}|stage={stage}|object={object_index}|{label}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


class PrivateAdamBasisController:
    """B4 controller reading only already-DP, actually-applied Adam update factors."""

    def __init__(self, config: B4Config, model, optimizer, manifest):
        config.validate()
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.original = optimizer.original_optimizer
        self.manifest = list(manifest)
        self.layout = audit_layout(self.manifest)
        if self.layout["projected_objects"] != 72:
            raise RuntimeError("B4 requires exactly 72 projected matrices")
        self.output_dir = config.result_dir / ("formal" if config.mode == "formal" else "smoke")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.spectra_dir = self.output_dir / "spectra"
        self.directions_dir = self.output_dir / "directions"
        self.snapshots_dir = self.output_dir / "snapshots"
        for directory in (self.spectra_dir, self.directions_dir, self.snapshots_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.step_path = self.output_dir / "step_metrics.csv"
        self.snapshot_path = self.output_dir / "snapshot_manifest.csv"
        self.stage_path = self.output_dir / "stage_summary.csv"
        self.transition_path = self.output_dir / "transitions.csv"
        self.event_path = self.output_dir / "controller_events.jsonl"
        self.summary_path = self.output_dir / "controller_summary.json"
        self.start_time = time.time()
        self._last_step_time = self.start_time
        self.last_step = 0
        self.stage = 0
        self.probe_block = 0
        self.current_main_rank = 0
        self.current_residual_rank = config.probe_rank
        self.current_rank = config.probe_rank
        self.current_main_bases: Optional[List[torch.Tensor]] = None
        self.current_residual_bases: Optional[List[torch.Tensor]] = None
        self.history: List[List[CompressedUpdate]] = [[] for _ in range(72)]
        self.recent_update_norms = deque(maxlen=20)
        self.recent_losses = deque(maxlen=20)
        self.pending_transition: Optional[Dict[str, object]] = None
        self.stop_requested = False
        self.status = "RUNNING"
        self.transitions = 0
        self.recoveries = 0
        self.snapshots = 0
        self.controller_seconds = 0.0
        self.max_history_bytes = 0
        self._entries = list(self._projected_entries())
        if len(self._entries) != 72:
            raise RuntimeError(f"B4 found {len(self._entries)} projected optimizer entries")
        for index, ((group, parameter, _), record) in enumerate(zip(self._entries, self.manifest)):
            if parameter is not record["parameter"]:
                raise RuntimeError(f"B4 optimizer/manifest order mismatch at object {index}")
            record["b4_index"] = index
        initial_bases = self._public_probe_bases(block=0)
        self._configure_bases(initial_bases)
        _append_jsonl(
            self.event_path,
            {
                "record_type": "controller_initialized",
                "mode": config.mode,
                "config": {**config.__dict__, "result_dir": str(config.result_dir)},
                "selector_input": "post_noise_post_adam_actual_applied_update_factors",
                "clean_gradient_access": False,
                "extra_data_queries": 0,
                "initial_probe_block": 0,
                "initial_rank": config.probe_rank,
                "layout": self.layout,
            },
        )

    def _projected_entries(self):
        for group in self.original.param_groups:
            if "rank" not in group:
                continue
            for parameter in group["params"]:
                yield group, parameter, self.original.state[parameter]

    def should_capture(self, next_step: int) -> bool:
        return int(next_step) % self.config.snapshot_interval == 0

    def _side(self, shape) -> str:
        return "right" if int(shape[0]) >= int(shape[1]) else "left"

    def _public_probe_bases(self, block: int) -> List[torch.Tensor]:
        result = []
        for index, record in enumerate(self.manifest):
            dimension = min(int(value) for value in record["shape"])
            result.append(
                public_orthonormal_basis(
                    dimension,
                    self.config.probe_rank,
                    _public_seed(self.config.projector_seed, block, index, "probe"),
                )
            )
        return result

    def _configure_bases(self, bases: Sequence[torch.Tensor]) -> None:
        if len(bases) != 72:
            raise RuntimeError("B4 basis count is not 72")
        ranks = {int(item.shape[1]) for item in bases}
        if len(ranks) != 1:
            raise RuntimeError(f"B4 bases have inconsistent ranks: {sorted(ranks)}")
        rank = next(iter(ranks))
        for (group, _, state), basis in zip(self._entries, bases):
            projector = state.get("projector")
            if projector is None:
                raise RuntimeError("B4 projected optimizer state has no projector")
            projector.configure_fixed_basis(basis.float())
            group["rank"] = rank
        self.current_rank = rank

    def _transport_and_configure(
        self, bases: Sequence[torch.Tensor], *, main_rank: int, residual_rank: int, label: str
    ) -> Dict[str, object]:
        started = time.time()
        old_rank = self.current_rank
        new_rank = int(bases[0].shape[1])
        retained_exact = True
        vmean_correct = True
        projected = 0
        for (group, parameter, state), basis in zip(self._entries, bases):
            if parameter.grad is not None or parameter.proj_grad is not None or parameter.summed_grad is not None:
                raise RuntimeError("B4 transition encountered uncleared gradient state")
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key not in state:
                    continue
                state[key], audit = transport_tensor(
                    state[key],
                    range(old_rank),
                    range(new_rank),
                    state_key=key,
                    force_all_new=True,
                    rank_axis=-1,
                )
                retained_exact = retained_exact and audit.retained_exact
                if key in {"exp_avg_sq", "max_exp_avg_sq"}:
                    vmean_correct = vmean_correct and audit.new_v_nonnegative in (None, True)
            state["projector"].configure_fixed_basis(basis.float())
            group["rank"] = new_rank
            projected += 1
        if projected != 72:
            raise RuntimeError("B4 transition did not cover 72 projected parameters")
        self.current_main_rank = int(main_rank)
        self.current_residual_rank = int(residual_rank)
        self.current_rank = new_rank
        self.transitions += 1
        return {
            "label": label,
            "old_rank": old_rank,
            "new_rank": new_rank,
            "projected_parameters": projected,
            "retained_exact": retained_exact,
            "vmean_correct": vmean_correct,
            "seconds": time.time() - started,
        }

    def _capture_snapshot(self, step: int) -> None:
        raw = self.original.last_b4_update_factors
        if raw is None or len(raw) != 72:
            raise RuntimeError("B4 snapshot did not receive 72 applied-update factors")
        stage_updates = []
        for index, item in enumerate(raw):
            if int(item["object_index"]) != index:
                raise RuntimeError("B4 factor order changed")
            compressed = compress_raw_factor(
                item,
                energy_threshold=self.config.factor_energy,
                rank_cap=self.config.factor_cap,
            )
            if compressed.step != step:
                raise RuntimeError(
                    f"B4 factor optimizer step={compressed.step}, logical step={step}"
                )
            self.history[index].append(compressed)
            stage_updates.append(compressed.cpu_payload())
            record = self.manifest[index]
            _append_csv(
                self.snapshot_path,
                {
                    "stage": self.stage,
                    "step": step,
                    "object_index": index,
                    "parameter_name": record["parameter_name"],
                    "side": compressed.side,
                    "original_rank": compressed.original_rank,
                    "retained_rank": compressed.retained_rank,
                    "relative_frobenius_error": compressed.relative_frobenius_error,
                    "left_shape": "x".join(map(str, compressed.left_vectors.shape)),
                    "right_shape": "x".join(map(str, compressed.right_vectors.shape)),
                    "singular_values": json.dumps(compressed.singular_values.tolist()),
                    "factor_sha256": _tensor_sha256(
                        compressed.left_vectors,
                        compressed.singular_values,
                        compressed.right_vectors,
                    ),
                },
                SNAPSHOT_FIELDS,
            )
        torch.save(stage_updates, self.snapshots_dir / f"stage{self.stage}_step{step:03d}.pt")
        self.snapshots += 1
        history_bytes = sum(
            item.left_vectors.numel() * item.left_vectors.element_size()
            + item.right_vectors.numel() * item.right_vectors.element_size()
            + item.singular_values.numel() * item.singular_values.element_size()
            for object_history in self.history
            for item in object_history
        )
        self.max_history_bytes = max(self.max_history_bytes, history_bytes)

    def _write_spectrum(self, stage: int, recovered) -> None:
        path = self.spectra_dir / f"stage{stage}_spectrum.csv"
        for index, item in enumerate(recovered):
            for direction, eigenvalue in enumerate(item.eigenvalues.tolist(), start=1):
                _append_csv(
                    path,
                    {
                        "object_index": index,
                        "parameter_name": self.manifest[index]["parameter_name"],
                        "side": self._side(self.manifest[index]["shape"]),
                        "direction": direction,
                        "eigenvalue": eigenvalue,
                        "orthogonality_error": item.orthogonality_error,
                    },
                    ["object_index", "parameter_name", "side", "direction", "eigenvalue", "orthogonality_error"],
                )

    def _overlap(self, new_main, old_bases) -> float:
        if old_bases is None or not new_main:
            return 0.0
        values = []
        for new, old in zip(new_main, old_bases):
            if old is None or not old.numel():
                values.append(0.0)
            else:
                values.append(float(torch.sum((old.double().t() @ new.double()) ** 2).item()) / new.shape[1])
        return sum(values) / len(values)

    def _save_gate_checkpoint(self, step: int, scheduler, privacy_engine, reasons: List[str]) -> None:
        if self.config.mode != "formal":
            return
        checkpoint = {
            "step": step,
            "status": "STOPPED_DIRECTION_GATE",
            "reasons": reasons,
            "model": {key: value.detach().cpu() for key, value in self.model.state_dict().items()},
            "optimizer": self.original.state_dict(),
            "scheduler": scheduler.state_dict(),
            "privacy_accountant": privacy_engine.accountant.state_dict(),
        }
        torch.save(checkpoint, self.output_dir / f"gate_stop_step{step:03d}.pt")

    def _recover_and_maybe_transition(self, step: int, scheduler, privacy_engine) -> None:
        recovery_start = time.time()
        expected = self.config.snapshots_per_stage
        counts = [len(items) for items in self.history]
        if set(counts) != {expected}:
            raise RuntimeError(f"B4 stage history count mismatch: {sorted(set(counts))}, expected={expected}")
        recovered = [recover_one_sided_history(items) for items in self.history]
        spectra = [item.eigenvalues for item in recovered]
        decision = choose_shared_rank(
            spectra,
            threshold=self.config.main_energy,
            minimum=self.config.main_min_rank,
            granularity=self.config.main_granularity,
        )
        recovery_seconds = time.time() - recovery_start
        factor_errors = [item.relative_frobenius_error for history in self.history for item in history]
        orth_errors = [item.orthogonality_error for item in recovered]
        selected_rank = int(decision["selected_rank"])
        reasons = []
        if max(factor_errors) > self.config.factor_error_gate:
            reasons.append("FACTOR_COMPRESSION_ERROR")
        if max(orth_errors) >= self.config.orthogonality_gate:
            reasons.append("DIRECTION_ORTHOGONALITY")
        if float(decision["flatness_ratio"]) < self.config.flatness_gate:
            reasons.append("FLAT_SPECTRUM")
        if selected_rank + self.config.residual_rank > self.config.executed_rank_cap:
            reasons.append("EXECUTED_RANK_CAP")
        if decision["k98"] is None:
            reasons.append("NO_K98")
        gate_pass = not reasons
        terminal = step >= self.config.max_steps
        old_main = self.current_main_bases
        old_residual = self.current_residual_bases
        new_main = [item.basis[:, :selected_rank].contiguous() for item in recovered]
        residuals = []
        residual_errors = []
        if gate_pass:
            for index, main in enumerate(new_main):
                residual, error = orthogonal_public_residual(
                    main,
                    self.config.residual_rank,
                    _public_seed(self.config.projector_seed, self.stage + 1, index, "residual"),
                )
                residuals.append(residual)
                residual_errors.append(error)
                if error >= self.config.orthogonality_gate:
                    reasons.append("RESIDUAL_ORTHOGONALITY")
            gate_pass = not reasons
        old_main_overlap = self._overlap(new_main, old_main)
        old_residual_overlap = self._overlap(new_main, old_residual)
        residual_entry_fraction = old_residual_overlap
        self._write_spectrum(self.stage, recovered)
        torch.save(
            {
                "stage": self.stage,
                "step": step,
                "selected_main_rank": selected_rank,
                "main_bases": [item.float().cpu() for item in new_main],
                "residual_bases": [item.float().cpu() for item in residuals],
                "decision": decision,
            },
            self.directions_dir / f"stage{self.stage}_directions.pt",
        )
        transition = None
        transition_seconds = 0.0
        if gate_pass and not terminal:
            combined = [torch.cat([main, residual], dim=1) for main, residual in zip(new_main, residuals)]
            old_median = statistics.median(self.recent_update_norms) if self.recent_update_norms else 0.0
            old_loss = self.recent_losses[-1] if self.recent_losses else 0.0
            transition = self._transport_and_configure(
                combined,
                main_rank=selected_rank,
                residual_rank=self.config.residual_rank,
                label=f"stage{self.stage}_to_{self.stage + 1}",
            )
            transition_seconds = float(transition["seconds"])
            self.current_main_bases = [item.cpu() for item in new_main]
            self.current_residual_bases = [item.cpu() for item in residuals]
            self.pending_transition = {
                "boundary": f"{step}->{step + 1}",
                "old_rank": transition["old_rank"],
                "new_rank": transition["new_rank"],
                "old_update_median20": old_median,
                "old_loss": old_loss,
                "vmean_correct": transition["vmean_correct"],
            }
        elif not gate_pass and not terminal:
            self.status = "STOPPED_DIRECTION_GATE"
            self.stop_requested = True
            self._save_gate_checkpoint(step, scheduler, privacy_engine, reasons)
        self.recoveries += 1
        _append_csv(
            self.stage_path,
            {
                "stage": self.stage,
                "end_step": step,
                "snapshot_count": expected,
                "r_available": decision["r_available"],
                "k95": decision["k95"],
                "k98": decision["k98"],
                "k99": decision["k99"],
                "selected_main_rank": selected_rank,
                "residual_rank": self.config.residual_rank,
                "next_executed_rank": selected_rank + self.config.residual_rank,
                "flatness_ratio": decision["flatness_ratio"],
                "coverage_at_selected": decision["coverage_at_selected"],
                "max_factor_error": max(factor_errors),
                "mean_factor_error": sum(factor_errors) / len(factor_errors),
                "max_orthogonality_error": max(orth_errors),
                "max_residual_cross_error": max(residual_errors) if residual_errors else "",
                "finite_positive_objects": len(recovered),
                "old_main_overlap": old_main_overlap,
                "old_residual_overlap": old_residual_overlap,
                "residual_entry_fraction": residual_entry_fraction,
                "recovery_seconds": recovery_seconds,
                "transition_seconds": transition_seconds,
                "gate_pass": gate_pass,
                "gate_reasons": json.dumps(reasons),
                "terminal_diagnostic": terminal,
            },
            STAGE_FIELDS,
        )
        _append_jsonl(
            self.event_path,
            {
                "record_type": "stage_recovery",
                "stage": self.stage,
                "step": step,
                "decision": {**decision, "coverage": {str(k): v for k, v in decision["coverage"].items()}},
                "gate_pass": gate_pass,
                "gate_reasons": reasons,
                "transition": transition,
                "selector_input": "historical_dp_adam_applied_update_factors_only",
            },
        )
        if gate_pass and not terminal:
            self.stage += 1
            self.history = [[] for _ in range(72)]

    def _switch_probe(self, step: int) -> None:
        self.probe_block += 1
        bases = self._public_probe_bases(self.probe_block)
        old_median = statistics.median(self.recent_update_norms) if self.recent_update_norms else 0.0
        old_loss = self.recent_losses[-1] if self.recent_losses else 0.0
        audit = self._transport_and_configure(
            bases,
            main_rank=0,
            residual_rank=self.config.probe_rank,
            label=f"probe{self.probe_block - 1}_to_probe{self.probe_block}",
        )
        self.pending_transition = {
            "boundary": f"{step}->{step + 1}",
            "old_rank": audit["old_rank"],
            "new_rank": audit["new_rank"],
            "old_update_median20": old_median,
            "old_loss": old_loss,
            "vmean_correct": audit["vmean_correct"],
        }
        _append_jsonl(self.event_path, {"record_type": "probe_switch", "step": step, **audit})

    def _finish_pending_transition(
        self, update_norm: float, loss: float, *, step: int, scheduler, privacy_engine
    ) -> None:
        if self.pending_transition is None:
            return
        item = self.pending_transition
        baseline = float(item["old_update_median20"])
        ratio = update_norm / baseline if baseline > 0.0 else 0.0
        status = "PASS"
        if not torch.isfinite(torch.tensor(update_norm)) or ratio > 10.0:
            status = "STOP_TRANSITION_SPIKE"
            self.status = status
            self.stop_requested = True
            self._save_gate_checkpoint(step, scheduler, privacy_engine, [status])
        elif ratio > 5.0:
            status = "TRANSITION_SPIKE"
        _append_csv(
            self.transition_path,
            {
                **item,
                "new_first_update": update_norm,
                "ratio": ratio,
                "new_loss": loss,
                "status": status,
            },
            TRANSITION_FIELDS,
        )
        self.pending_transition = None

    def on_step(self, *, step: int, loss: float, scheduler, privacy_engine) -> bool:
        started = time.time()
        if step != self.last_step + 1:
            raise RuntimeError(f"B4 steps are not contiguous: previous={self.last_step}, current={step}")
        self.last_step = step
        accountant_steps = sum(int(count) for _, _, count in privacy_engine.accountant.history)
        noise_count = int(self.optimizer.noise_injection_count)
        if accountant_steps != step or noise_count != step:
            raise RuntimeError(
                f"B4 privacy event mismatch step={step}, noise={noise_count}, accountant={accountant_steps}"
            )
        update_norm = float(self.original.last_projected_parameter_update_l2 or 0.0)
        noisy_norm = float(self.original.last_noisy_projected_grad_l2 or 0.0)
        executed_stage = self.stage
        executed_probe_block = self.probe_block
        executed_main_rank = self.current_main_rank
        executed_residual_rank = self.current_residual_rank
        executed_rank = self.current_rank
        self._finish_pending_transition(
            update_norm, loss, step=step, scheduler=scheduler, privacy_engine=privacy_engine
        )
        snapshot = self.should_capture(step)
        if snapshot:
            self._capture_snapshot(step)
        probe_switch = (
            self.stage == 0
            and step < self.config.stage_length
            and step % self.config.probe_block_steps == 0
        )
        stage_boundary = step % self.config.stage_length == 0
        direction_refresh = False
        transition = False
        if stage_boundary:
            direction_refresh = True
            self._recover_and_maybe_transition(step, scheduler, privacy_engine)
            transition = not self.stop_requested and step < self.config.max_steps
        elif probe_switch:
            self._switch_probe(step)
            transition = True
        now = time.time()
        _append_csv(
            self.step_path,
            {
                "step": step,
                "stage": executed_stage,
                "projector_block": executed_probe_block if executed_stage == 0 else "structured",
                "main_rank": executed_main_rank,
                "residual_rank": executed_residual_rank,
                "executed_rank": executed_rank,
                "carrier_coordinates": executed_rank * self.layout["coordinates_per_direction"],
                "loss": loss,
                "noisy_carrier_norm": noisy_norm,
                "applied_projected_update_norm": update_norm,
                "learning_rate": float(scheduler.get_last_lr()[0]),
                "noise_count": noise_count,
                "accountant_steps": accountant_steps,
                "step_wall_seconds": now - self._last_step_time,
                "run_wall_seconds": now - self.start_time,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "snapshot": snapshot,
                "direction_refresh": direction_refresh,
                "transition": transition,
                "status": self.status,
            },
            STEP_FIELDS,
        )
        self._last_step_time = now
        self.recent_update_norms.append(update_norm)
        self.recent_losses.append(loss)
        self.controller_seconds += time.time() - started
        return self.stop_requested

    def finalize(self, privacy_engine) -> Dict[str, object]:
        accountant_steps = sum(int(count) for _, _, count in privacy_engine.accountant.history)
        noise_count = int(self.optimizer.noise_injection_count)
        if not (accountant_steps == noise_count == self.last_step):
            raise RuntimeError("B4 final update/noise/accountant counts disagree")
        if self.status == "RUNNING":
            self.status = "CONTROLLER_COMPLETE" if self.last_step == self.config.max_steps else "STOPPED_EARLY"
        summary = {
            "status": self.status,
            "mode": self.config.mode,
            "logical_steps": self.last_step,
            "noise_injections": noise_count,
            "accountant_steps": accountant_steps,
            "snapshots": self.snapshots,
            "recoveries": self.recoveries,
            "transitions": self.transitions,
            "final_main_rank": self.current_main_rank,
            "final_residual_rank": self.current_residual_rank,
            "final_executed_rank": self.current_rank,
            "max_history_bytes": self.max_history_bytes,
            "controller_seconds": self.controller_seconds,
            "wall_seconds": time.time() - self.start_time,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "privacy_history": privacy_engine.accountant.history,
            "tau_squared": self.config.tau_squared,
            "selector_extra_data_queries": 0,
            "selector_extra_gaussian_mechanisms": 0,
        }
        self.summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _append_jsonl(self.event_path, {"record_type": "controller_finalized", **summary})
        return summary
