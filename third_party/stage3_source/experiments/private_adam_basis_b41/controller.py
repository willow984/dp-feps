from __future__ import annotations

import csv
import hashlib
import json
import statistics
import time
from collections import deque
from pathlib import Path

import torch

from experiments.dynamic_carrier_b3.carrier_layout import audit_layout
from experiments.dynamic_carrier_b3.state_transport import transport_tensor
from experiments.private_adam_basis_b4.recovery import (
    orthogonal_public_residual,
    public_orthonormal_basis,
    recover_one_sided_history,
)

from .config import B41Config
from .exact_factors import exact_factorize, exact_reconstruction_error, factor_bytes
from .replay import all_rank_diagnostics, recover_in_reference, replay_stage, selected_for_threshold


def append_csv(path, row, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})


def append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def public_seed(root, stage, object_index, label):
    value = f"dpgrape-b41|root={root}|stage={stage}|object={object_index}|{label}".encode("ascii")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little") % (2**63 - 1)


def tensor_sha(*values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


STEP_FIELDS = ["step", "stage", "carrier", "main_rank", "residual_rank", "executed_rank",
               "carrier_coordinates", "loss", "noisy_carrier_norm", "applied_update_norm",
               "noise_count", "accountant_steps", "snapshot", "refresh", "status",
               "step_wall_seconds", "run_wall_seconds", "peak_allocated_bytes", "peak_reserved_bytes"]
STAGE_FIELDS = ["branch_id", "stage", "end_step", "snapshot_count", "r_available", "k90", "k95", "k98", "k99",
                "threshold", "selected_main_rank", "residual_rank", "next_executed_rank", "flatness_ratio",
                "top1_energy", "coverage_selected", "max_exact_error", "mean_exact_error", "factor_bytes",
                "max_orthogonality_error", "old_main_overlap", "old_residual_overlap", "gate_pass", "gate_reasons",
                "recovery_seconds", "terminal"]
TRANSITION_FIELDS = ["boundary", "old_rank", "new_rank", "old_update_median20", "new_first_update", "ratio",
                     "old_loss", "new_loss", "vmean_correct", "status"]
SNAPSHOT_FIELDS = ["stage", "step", "object_index", "parameter_name", "side", "actual_rank", "saved_rank",
                   "factor_bytes", "reconstruction_error", "factor_sha256"]


class ExactHistoryController:
    def __init__(self, config: B41Config, model, optimizer, manifest):
        config.validate()
        self.config, self.model, self.optimizer = config, model, optimizer
        self.original = optimizer.original_optimizer
        self.manifest = list(manifest)
        self.layout = audit_layout(self.manifest)
        if self.layout["projected_objects"] != 72:
            raise RuntimeError("B4.1 requires 72 projected matrices")
        self.entries = [(g, p, self.original.state[p]) for g in self.original.param_groups if "rank" in g for p in g["params"]]
        if len(self.entries) != 72:
            raise RuntimeError("B4.1 optimizer layout is not 72 objects")
        self.output_dir = config.result_dir / ("common_prefix" if config.is_common else f"branches/{config.branch_id}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for name in ("spectra", "directions", "replay"):
            (self.output_dir / name).mkdir(exist_ok=True)
        self.step_path = self.output_dir / "step_metrics.csv"
        self.stage_path = self.output_dir / "stage_summary.csv"
        self.snapshot_path = self.output_dir / "snapshot_manifest.csv"
        self.transition_path = self.output_dir / "transitions.csv"
        self.event_path = self.output_dir / "controller_events.jsonl"
        self.summary_path = self.output_dir / "controller_summary.json"
        self.start_time = self.last_time = time.time()
        self.stop_requested = False
        self.status = "RUNNING"
        self.recent_updates, self.recent_losses = deque(maxlen=20), deque(maxlen=20)
        self.pending_transition = None
        self.history = [[] for _ in range(72)]
        self.snapshot_ordinal = 0
        self.snapshots = self.recoveries = self.transitions = 0
        self.max_history_bytes = 0
        self.exact_errors = []
        self.current_main_bases = None
        self.current_residual_bases = None
        if config.is_common:
            self.last_step, self.stage, self.probe_block = 0, 0, 0
            self.current_main_rank, self.current_residual_rank, self.current_rank = 0, config.probe_rank, config.probe_rank
            self.current_bases = self._probe_bases(0)
            self._configure(self.current_bases)
        else:
            self.last_step, self.stage, self.probe_block = config.stage_length, 1, None
            common = torch.load(config.common_direction_path, map_location="cpu", weights_only=False)
            decision = common["decision"]
            selected = selected_for_threshold(decision, config.threshold)
            if selected is None:
                raise RuntimeError(f"Common spectrum has no rank for threshold={config.threshold}")
            main = [basis[:, :selected].contiguous() for basis in common["recovered_bases"]]
            residual8 = [
                orthogonal_public_residual(basis, 8, public_seed(config.projector_seed, 1, index, "residual8"))[0]
                for index, basis in enumerate(main)
            ]
            residual = [item[:, :config.residual_rank].contiguous() for item in residual8]
            combined = [torch.cat([a, b], dim=1) for a, b in zip(main, residual)]
            if selected + config.residual_rank > config.executed_rank_cap:
                raise RuntimeError("Common B4.1 branch rank exceeds cap")
            # The resumed common-prefix optimizer still has the rank-8 probe
            # coordinates.  State transport must therefore see 8 as the old
            # rank; assigning the branch rank before transport silently skips
            # initialization of the newly introduced Adam coordinates.
            self.current_main_bases = None
            self.current_residual_bases = [basis.clone() for basis in common["final_probe_bases"]]
            self.current_bases = list(self.current_residual_bases)
            self.current_main_rank, self.current_residual_rank = 0, config.probe_rank
            self.current_rank = config.probe_rank
            audit = self._transport_and_configure(combined, selected, config.residual_rank, "common_to_branch")
            self.current_main_bases, self.current_residual_bases = main, residual
            self.pending_transition = {"boundary": f"{config.stage_length}->{config.stage_length+1}",
                                       "old_rank": audit["old_rank"], "new_rank": audit["new_rank"],
                                       "old_update_median20": 0.0, "old_loss": 0.0,
                                       "vmean_correct": audit["vmean_correct"]}
        append_jsonl(self.event_path, {"record_type": "initialized", "mode": config.mode,
                     "branch_id": config.branch_id, "threshold": config.threshold,
                     "residual_rank": config.residual_rank, "selector_input": "exact_historical_dp_adam_updates",
                     "extra_queries": 0, "extra_gaussian_mechanisms": 0, "layout": self.layout})

    def should_capture(self, next_step):
        return int(next_step) % self.config.snapshot_interval == 0

    def _probe_bases(self, block):
        return [public_orthonormal_basis(min(record["shape"]), self.config.probe_rank,
                                        public_seed(self.config.projector_seed, block, i, "probe"))
                for i, record in enumerate(self.manifest)]

    def _configure(self, bases):
        rank = bases[0].shape[1]
        for (group, _, state), basis in zip(self.entries, bases):
            state["projector"].configure_fixed_basis(basis.float())
            group["rank"] = rank

    def _transport_and_configure(self, bases, main_rank, residual_rank, label):
        old_rank, new_rank = self.current_rank, bases[0].shape[1]
        vmean = True
        for (group, parameter, state), basis in zip(self.entries, bases):
            if any(value is not None for value in (parameter.grad, parameter.proj_grad, parameter.summed_grad)):
                raise RuntimeError("B4.1 transition encountered uncleared gradients")
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    state[key], audit = transport_tensor(state[key], range(old_rank), range(new_rank),
                                                         state_key=key, force_all_new=True, rank_axis=-1)
                    if key != "exp_avg":
                        vmean = vmean and audit.new_v_nonnegative in (None, True)
            state["projector"].configure_fixed_basis(basis.float())
            group["rank"] = new_rank
        self.current_rank, self.current_main_rank, self.current_residual_rank = new_rank, main_rank, residual_rank
        self.current_bases = list(bases)
        self.transitions += 1
        return {"label": label, "old_rank": old_rank, "new_rank": new_rank,
                "vmean_correct": vmean, "projected_parameters": 72}

    def _capture(self, step):
        raw = self.original.last_b4_update_factors
        if raw is None or len(raw) != 72:
            raise RuntimeError("B4.1 snapshot lacks 72 exact raw factors")
        self.snapshot_ordinal += 1
        audit_this_snapshot = self.snapshot_ordinal in {2, 7}
        for index, value in enumerate(raw):
            item = exact_factorize(value, self.config.exact_relative_tolerance)
            error = exact_reconstruction_error(value, item) if audit_this_snapshot else None
            if error is not None:
                self.exact_errors.append(error)
            self.history[index].append(item)
            append_csv(self.snapshot_path, {"stage": self.stage, "step": step, "object_index": index,
                       "parameter_name": self.manifest[index]["parameter_name"], "side": item.side,
                       "actual_rank": item.original_rank, "saved_rank": item.retained_rank,
                       "factor_bytes": factor_bytes(item), "reconstruction_error": error if error is not None else "",
                       "factor_sha256": tensor_sha(item.left_vectors, item.singular_values, item.right_vectors)}, SNAPSHOT_FIELDS)
        self.snapshots += 1
        current = sum(factor_bytes(item) for history in self.history for item in history)
        self.max_history_bytes = max(self.max_history_bytes, current)

    def _recover(self, step, terminal=False):
        started = time.time()
        if {len(items) for items in self.history} != {self.config.snapshots_per_stage}:
            raise RuntimeError("B4.1 exact stage does not have ten snapshots per object")
        reference = None if self.stage == 0 else self.current_bases
        recovered = [
            recover_one_sided_history(items) if reference is None else recover_in_reference(items, basis)
            for items, basis in zip(self.history, reference or [None] * 72)
        ]
        decision = all_rank_diagnostics([item.eigenvalues for item in recovered], self.config.granularity, self.config.minimum_rank)
        selected = selected_for_threshold(decision, self.config.threshold)
        errors = list(self.exact_errors)
        reasons = []
        if selected is None:
            reasons.append("NO_THRESHOLD_RANK")
            selected = decision["r_available"]
        if errors and max(errors) >= self.config.reconstruction_gate:
            reasons.append("EXACT_RECONSTRUCTION_ERROR")
        if selected + self.config.residual_rank > self.config.executed_rank_cap:
            reasons.append("ENGINEERING_CAP_HIT")
        orth = max(item.orthogonality_error for item in recovered)
        if orth >= self.config.orthogonality_gate:
            reasons.append("ORTHOGONALITY_ERROR")
        spectra_total = sum(float(item.eigenvalues.sum()) for item in recovered)
        top1 = sum(float(item.eigenvalues[0]) for item in recovered) / spectra_total
        old_main_overlap = old_residual_overlap = 0.0
        new_main = [item.basis[:, :selected].float().contiguous() for item in recovered]
        if self.current_main_bases is not None:
            old_main_overlap = sum(float(torch.sum((old.double().t() @ new.double()) ** 2) / new.shape[1])
                                   for old, new in zip(self.current_main_bases, new_main)) / 72
        if self.current_residual_bases is not None:
            old_residual_overlap = sum(float(torch.sum((old.double().t() @ new.double()) ** 2) / new.shape[1])
                                       for old, new in zip(self.current_residual_bases, new_main)) / 72
        replay_rows = replay_stage(self.history, reference_bases=reference,
                                   granularity=self.config.granularity, minimum=self.config.minimum_rank)
        replay_path = self.output_dir / "replay" / f"stage{self.stage}_summary.csv"
        for row in replay_rows:
            append_csv(replay_path, row, list(row))
        spectra_path = self.output_dir / "spectra" / f"stage{self.stage}.csv"
        for index, item in enumerate(recovered):
            for direction, eigenvalue in enumerate(item.eigenvalues.tolist(), 1):
                append_csv(spectra_path, {"object_index": index, "direction": direction,
                           "eigenvalue": eigenvalue, "orthogonality_error": item.orthogonality_error},
                           ["object_index", "direction", "eigenvalue", "orthogonality_error"])
        torch.save({"stage": self.stage, "step": step, "decision": decision,
                    "recovered_bases": [item.basis.float().cpu() for item in recovered]},
                   self.output_dir / "directions" / f"stage{self.stage}.pt")
        if self.config.is_common:
            torch.save({"stage": 0, "step": step, "decision": decision,
                        "recovered_bases": [item.basis.float().cpu() for item in recovered],
                        "final_probe_bases": [item.float().cpu() for item in self.current_bases]},
                       self.output_dir / "common_directions.pt")
            self.status, self.stop_requested = "COMMON_PREFIX_COMPLETE", True
        elif reasons and not terminal:
            self.status, self.stop_requested = reasons[0], True
        elif not terminal:
            residual8 = [orthogonal_public_residual(main, 8, public_seed(self.config.projector_seed,
                          self.stage + 1, index, "residual8"))[0].float() for index, main in enumerate(new_main)]
            residual = [item[:, :self.config.residual_rank].contiguous() for item in residual8]
            combined = [torch.cat([main, extra], 1) for main, extra in zip(new_main, residual)]
            old_median = statistics.median(self.recent_updates) if self.recent_updates else 0.0
            old_loss = self.recent_losses[-1] if self.recent_losses else 0.0
            audit = self._transport_and_configure(combined, selected, self.config.residual_rank,
                                                  f"stage{self.stage}_to_{self.stage+1}")
            self.current_main_bases, self.current_residual_bases = new_main, residual
            self.pending_transition = {"boundary": f"{step}->{step+1}", "old_rank": audit["old_rank"],
                                       "new_rank": audit["new_rank"], "old_update_median20": old_median,
                                       "old_loss": old_loss, "vmean_correct": audit["vmean_correct"]}
        gate_pass = not reasons
        append_csv(self.stage_path, {"branch_id": self.config.branch_id, "stage": self.stage, "end_step": step,
                   "snapshot_count": self.config.snapshots_per_stage, "r_available": decision["r_available"],
                   "k90": decision["k90"], "k95": decision["k95"], "k98": decision["k98"], "k99": decision["k99"],
                   "threshold": self.config.threshold, "selected_main_rank": selected,
                   "residual_rank": self.config.residual_rank, "next_executed_rank": selected+self.config.residual_rank,
                   "flatness_ratio": decision["flatness_ratio"], "top1_energy": top1,
                   "coverage_selected": decision["coverage"].get(selected),
                   "max_exact_error": max(errors) if errors else 0.0, "mean_exact_error": sum(errors)/len(errors) if errors else 0.0,
                   "factor_bytes": sum(factor_bytes(item) for history in self.history for item in history),
                   "max_orthogonality_error": orth, "old_main_overlap": old_main_overlap,
                   "old_residual_overlap": old_residual_overlap, "gate_pass": gate_pass,
                   "gate_reasons": json.dumps(reasons), "recovery_seconds": time.time()-started, "terminal": terminal}, STAGE_FIELDS)
        append_jsonl(self.event_path, {"record_type": "stage_recovery", "stage": self.stage, "step": step,
                     "decision": {**decision, "coverage": {str(k): v for k, v in decision["coverage"].items()}},
                     "selected_rank": selected, "gate_pass": gate_pass, "gate_reasons": reasons,
                     "old_main_overlap": old_main_overlap, "old_residual_overlap": old_residual_overlap})
        self.recoveries += 1
        if not self.stop_requested and not terminal:
            self.stage += 1
            self.history = [[] for _ in range(72)]
            self.snapshot_ordinal = 0
            self.exact_errors = []

    def _switch_probe(self, step):
        self.probe_block += 1
        bases = self._probe_bases(self.probe_block)
        audit = self._transport_and_configure(bases, 0, self.config.probe_rank, "probe_switch")
        self.pending_transition = {"boundary": f"{step}->{step+1}", "old_rank": audit["old_rank"],
                                   "new_rank": audit["new_rank"],
                                   "old_update_median20": statistics.median(self.recent_updates) if self.recent_updates else 0.0,
                                   "old_loss": self.recent_losses[-1] if self.recent_losses else 0.0,
                                   "vmean_correct": audit["vmean_correct"]}

    def _finish_transition(self, update, loss):
        if self.pending_transition is None:
            return
        old = float(self.pending_transition["old_update_median20"])
        ratio = update / old if old else 0.0
        status = "PASS" if torch.isfinite(torch.tensor(update)) and ratio <= 10 else "TRANSITION_SPIKE_STOP"
        if status != "PASS":
            self.status, self.stop_requested = status, True
        append_csv(self.transition_path, {**self.pending_transition, "new_first_update": update,
                   "ratio": ratio, "new_loss": loss, "status": status}, TRANSITION_FIELDS)
        self.pending_transition = None

    def on_step(self, *, step, loss, scheduler, privacy_engine):
        started = time.time()
        if step != self.last_step + 1:
            raise RuntimeError(f"B4.1 non-contiguous step {self.last_step}->{step}")
        self.last_step = step
        accountant = sum(int(count) for _, _, count in privacy_engine.accountant.history)
        noise = int(self.optimizer.noise_injection_count)
        if accountant != step or noise != step:
            raise RuntimeError(f"B4.1 privacy mismatch step={step}, noise={noise}, accountant={accountant}")
        update = float(self.original.last_projected_parameter_update_l2 or 0.0)
        noisy = float(self.original.last_noisy_projected_grad_l2 or 0.0)
        executed = (self.stage, self.current_main_rank, self.current_residual_rank, self.current_rank,
                    self.probe_block if self.stage == 0 else "structured")
        self._finish_transition(update, loss)
        snapshot = self.should_capture(step)
        if snapshot:
            self._capture(step)
        refresh = False
        if step % self.config.stage_length == 0:
            refresh = True
            self._recover(step, terminal=(step >= self.config.max_steps and not self.config.is_common))
        elif self.config.is_common and step < self.config.stage_length and step % self.config.probe_block_steps == 0:
            self._switch_probe(step)
        now = time.time()
        append_csv(self.step_path, {"step": step, "stage": executed[0], "carrier": executed[4],
                   "main_rank": executed[1], "residual_rank": executed[2], "executed_rank": executed[3],
                   "carrier_coordinates": executed[3]*self.layout["coordinates_per_direction"], "loss": loss,
                   "noisy_carrier_norm": noisy, "applied_update_norm": update, "noise_count": noise,
                   "accountant_steps": accountant, "snapshot": snapshot, "refresh": refresh, "status": self.status,
                   "step_wall_seconds": now-self.last_time, "run_wall_seconds": now-self.start_time,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}, STEP_FIELDS)
        self.last_time = now
        self.recent_updates.append(update); self.recent_losses.append(loss)
        return self.stop_requested

    def finalize(self, privacy_engine):
        accountant = sum(int(count) for _, _, count in privacy_engine.accountant.history)
        noise = int(self.optimizer.noise_injection_count)
        if accountant != noise or accountant != self.last_step:
            raise RuntimeError("B4.1 final privacy counts disagree")
        if self.status == "RUNNING":
            self.status = "COMPLETE" if self.last_step == self.config.max_steps else "STOPPED_EARLY"
        summary = {"branch_id": self.config.branch_id, "mode": self.config.mode, "status": self.status,
                   "threshold": self.config.threshold, "residual_rank": self.config.residual_rank,
                   "logical_steps": self.last_step, "noise_injections": noise, "accountant_steps": accountant,
                   "snapshots": self.snapshots, "recoveries": self.recoveries, "transitions": self.transitions,
                   "final_main_rank": self.current_main_rank, "final_residual_rank": self.current_residual_rank,
                   "final_executed_rank": self.current_rank, "max_history_bytes": self.max_history_bytes,
                   "wall_seconds": time.time()-self.start_time, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "privacy_history": privacy_engine.accountant.history,
                   "selector_extra_data_queries": 0, "selector_extra_gaussian_mechanisms": 0,
                   "tau_squared": self.config.tau_squared}
        self.summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        return summary
