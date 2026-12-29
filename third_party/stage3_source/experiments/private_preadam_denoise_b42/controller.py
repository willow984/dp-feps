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
from experiments.private_adam_basis_b4.recovery import orthogonal_public_residual, public_orthonormal_basis
from experiments.private_adam_basis_b41.exact_factors import exact_reconstruction_error

from .analytic_noise_floor import build_gram_geometry, correct_geometry
from .config import B42Config, FORMAL_CONFIGS, config_key
from .preadam_snapshot import make_snapshot, tensor_sha
from .temporal_consistency import temporal_consistency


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
    value = f"dpgrape-b42|root={root}|stage={stage}|object={object_index}|{label}".encode("ascii")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little") % (2**63 - 1)


def rank_diagnostics(spectra, minimum=4, granularity=4):
    values = [torch.clamp(item.detach().double().cpu(), min=0.0) for item in spectra]
    available = min(int(item.numel()) for item in values)
    total = sum(float(item.sum()) for item in values)
    candidates = list(range(minimum, available + 1, granularity))
    if not candidates and available > 0:
        candidates = [available]
    coverage = {
        rank: (sum(float(item[:rank].sum()) for item in values) / total if total > 0 else 0.0)
        for rank in candidates
    }
    def select(target):
        return next((rank for rank in candidates if coverage[rank] >= target), None)
    return {
        "r_available": available, "total_selector_energy": total, "coverage": coverage,
        "k90": select(.90), "k95": select(.95), "k98": select(.98),
    }


STEP_FIELDS = ["step", "stage", "carrier", "main_rank", "residual_rank", "executed_rank",
               "carrier_coordinates", "loss", "noisy_carrier_norm", "applied_update_norm",
               "noise_count", "accountant_steps", "snapshot", "refresh", "status",
               "step_wall_seconds", "run_wall_seconds", "peak_allocated_bytes", "peak_reserved_bytes"]
STAGE_FIELDS = ["run", "method", "alpha", "stage", "end_step", "r_available", "observed_trace",
                "noise_trace", "corrected_positive_trace", "negative_trace", "negative_ratio",
                "positive_count_min", "top1_ratio", "top4_ratio", "k90", "k95", "k98",
                "pre_temporal_k95", "selected_main_rank", "residual_rank", "next_executed_rank",
                "no_reliable_signal", "early_trace", "late_trace", "early_late_overlap",
                "single_window_ratio", "old_residual_overlap", "factor_bytes", "max_exact_error",
                "mean_exact_error", "recovery_seconds", "gate_pass", "gate_reasons", "terminal"]
SNAPSHOT_FIELDS = ["stage", "step", "object_index", "parameter_name", "side", "actual_rank",
                   "saved_rank", "factor_bytes", "noise_std", "nonrank_dimension", "source",
                   "contains_prenoise", "reconstruction_error", "factor_sha256"]
TRANSITION_FIELDS = ["boundary", "old_rank", "new_rank", "old_update_median20", "new_first_update",
                     "ratio", "old_loss", "new_loss", "vmean_correct", "status"]
SPECTRUM_FIELDS = ["run", "stage", "end_step", "object_index", "direction", "observed_eigenvalue",
                   "corrected_raw_eigenvalue", "corrected_positive_eigenvalue", "selector_score",
                   "early_energy", "late_energy"]


class PreadamDenoiseController:
    def __init__(self, config: B42Config, model, optimizer, manifest):
        config.validate()
        self.config, self.model, self.optimizer = config, model, optimizer
        self.original = optimizer.original_optimizer
        self.manifest = list(manifest)
        self.layout = audit_layout(self.manifest)
        self.entries = [(g, p, self.original.state[p]) for g in self.original.param_groups if "rank" in g for p in g["params"]]
        if self.layout["projected_objects"] != 72 or len(self.entries) != 72:
            raise RuntimeError("B4.2 requires exactly 72 projected matrices")
        self.output_dir = config.result_dir / ("common_prefix" if config.is_common else f"branches/{config.branch_id}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "corrected_spectra").mkdir(exist_ok=True)
        self.step_path = self.output_dir / "step_metrics.csv"
        self.stage_path = self.output_dir / "stage_summary.csv"
        self.snapshot_path = self.output_dir / "snapshot_manifest.csv"
        self.transition_path = self.output_dir / "transitions.csv"
        self.event_path = self.output_dir / "controller_events.jsonl"
        self.direction_path = self.output_dir / "direction_manifest.csv"
        self.summary_path = self.output_dir / "controller_summary.json"
        self.start_time = self.last_time = time.time()
        self.stop_requested = False
        self.status = "RUNNING"
        self.recent_updates, self.recent_losses = deque(maxlen=20), deque(maxlen=20)
        self.pending_transition = None
        self.history = [[] for _ in range(72)]
        self.snapshot_ordinal = self.snapshots = self.recoveries = self.transitions = 0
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
            selections = torch.load(config.common_selection_path, map_location="cpu", weights_only=False)
            key = config_key(config.method, config.alpha)
            if key not in selections["selections"]:
                raise RuntimeError(f"B4.2 common selection lacks {key}")
            selected = selections["selections"][key]
            main = [basis.float().cpu().contiguous() for basis in selected["main_bases"]]
            main_rank = int(selected["selected_main_rank"])
            residual = [orthogonal_public_residual(basis, config.residual_rank,
                        public_seed(config.projector_seed, 1, index, "residual4"))[0].float()
                        for index, basis in enumerate(main)]
            combined = [torch.cat([a, b], 1) for a, b in zip(main, residual)]
            if main_rank + config.residual_rank > config.executed_rank_cap:
                raise RuntimeError("B4.2 common branch rank exceeds cap")
            self.current_main_bases = None
            self.current_residual_bases = [basis.clone() for basis in selections["final_probe_bases"]]
            self.current_bases = list(self.current_residual_bases)
            self.current_main_rank, self.current_residual_rank, self.current_rank = 0, config.probe_rank, config.probe_rank
            audit = self._transport_and_configure(combined, main_rank, config.residual_rank, "common_to_branch")
            self.current_main_bases, self.current_residual_bases = main, residual
            self.pending_transition = {"boundary": f"{config.stage_length}->{config.stage_length+1}",
                                       "old_rank": audit["old_rank"], "new_rank": audit["new_rank"],
                                       "old_update_median20": 0.0, "old_loss": 0.0,
                                       "vmean_correct": audit["vmean_correct"]}
        append_jsonl(self.event_path, {"record_type": "initialized", "mode": config.mode,
                     "branch_id": config.branch_id, "method": config.method, "alpha": config.alpha,
                     "selector_input": "post_noise_pre_adam_exact_factors", "extra_private_queries": 0,
                     "extra_gaussian_mechanisms": 0, "reliable_trace_fraction": config.reliable_trace_fraction})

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
                raise RuntimeError("B4.2 transition encountered uncleared gradients")
            for state_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if state_key in state:
                    state[state_key], audit = transport_tensor(state[state_key], range(old_rank), range(new_rank),
                                                                 state_key=state_key, force_all_new=True, rank_axis=-1)
                    if state_key != "exp_avg":
                        vmean = vmean and audit.new_v_nonnegative in (None, True)
            state["projector"].configure_fixed_basis(basis.float())
            group["rank"] = new_rank
        self.current_rank, self.current_main_rank, self.current_residual_rank = new_rank, main_rank, residual_rank
        self.current_bases = list(bases)
        self.transitions += 1
        return {"label": label, "old_rank": old_rank, "new_rank": new_rank, "vmean_correct": vmean}

    def _capture(self, step):
        raw = self.optimizer.last_b42_preadam_factors
        if raw is None or len(raw) != 72:
            raise RuntimeError("B4.2 snapshot lacks 72 post-noise/pre-Adam factors")
        self.snapshot_ordinal += 1
        audit_snapshot = self.snapshot_ordinal in {2, 7}
        for index, value in enumerate(raw):
            if int(value["optimizer_step"]) != step:
                raise RuntimeError("B4.2 pre-Adam factor step mismatch")
            item = make_snapshot(value, self.config.exact_relative_tolerance)
            error = exact_reconstruction_error(value, item.factor) if audit_snapshot else None
            if error is not None:
                self.exact_errors.append(error)
            self.history[index].append(item)
            append_csv(self.snapshot_path, {
                "stage": self.stage, "step": step, "object_index": index,
                "parameter_name": self.manifest[index]["parameter_name"], "side": item.factor.side,
                "actual_rank": item.factor.original_rank, "saved_rank": item.factor.retained_rank,
                "factor_bytes": item.bytes, "noise_std": item.noise_std,
                "nonrank_dimension": item.nonrank_dimension, "source": item.source,
                "contains_prenoise": False, "reconstruction_error": error if error is not None else "",
                "factor_sha256": tensor_sha(item.factor.left_vectors, item.factor.singular_values,
                                               item.factor.right_vectors, item.carrier_basis)}, SNAPSHOT_FIELDS)
        self.snapshots += 1
        current = sum(item.bytes for history in self.history for item in history)
        self.max_history_bytes = max(self.max_history_bytes, current)

    def _analyse(self, histories, method, alpha, *, run, step):
        object_results = []
        spectra = []
        pre_temporal = []
        for index, items in enumerate(histories):
            geometry = build_gram_geometry(items)
            corrected = correct_geometry(geometry, alpha)
            if method == "m12":
                temporal = temporal_consistency(items, alpha)
                basis, scores = temporal.physical_basis, temporal.scores
                early, late = temporal.early_energy, temporal.late_energy
                early_trace, late_trace = temporal.early_trace, temporal.late_trace
                overlap, single = temporal.early_late_overlap, temporal.single_window_ratio
            else:
                basis, scores = corrected.physical_basis, corrected.positive_eigenvalues
                early = late = torch.zeros_like(scores)
                early_trace = late_trace = overlap = single = 0.0
            observed_values = torch.linalg.eigvalsh(geometry.observed).flip(0)
            object_results.append({"basis": basis.float().cpu(), "scores": scores.double().cpu(),
                                   "corrected": corrected, "observed_values": observed_values,
                                   "early": early.double().cpu(), "late": late.double().cpu(),
                                   "early_trace": early_trace, "late_trace": late_trace,
                                   "overlap": overlap, "single": single})
            spectra.append(scores)
            pre_temporal.append(corrected.positive_eigenvalues)
        decision = rank_diagnostics(spectra, self.config.minimum_rank, self.config.granularity)
        before = rank_diagnostics(pre_temporal, self.config.minimum_rank, self.config.granularity)
        observed_trace = sum(item["corrected"].observed_trace for item in object_results)
        noise_trace = sum(item["corrected"].noise_trace for item in object_results)
        corrected_trace = sum(item["corrected"].corrected_positive_trace for item in object_results)
        negative_trace = sum(item["corrected"].negative_trace for item in object_results)
        selector_energy = decision["total_selector_energy"]
        reliable = alpha == 0 or selector_energy > self.config.reliable_trace_fraction * noise_trace
        selected = decision["k95"] if reliable else None
        top1 = sum(float(item["scores"][0]) for item in object_results) / selector_energy if selector_energy else 0.0
        top4 = sum(float(item["scores"][:4].sum()) for item in object_results) / selector_energy if selector_energy else 0.0
        spectrum_path = self.output_dir / "corrected_spectra" / f"stage{self.stage}_{run}.csv"
        for index, item in enumerate(object_results):
            corrected = item["corrected"]
            for direction in range(decision["r_available"]):
                append_csv(spectrum_path, {
                    "run": run, "stage": self.stage, "end_step": step, "object_index": index,
                    "direction": direction + 1, "observed_eigenvalue": float(item["observed_values"][direction]),
                    "corrected_raw_eigenvalue": float(corrected.raw_eigenvalues[direction]),
                    "corrected_positive_eigenvalue": float(corrected.positive_eigenvalues[direction]),
                    "selector_score": float(item["scores"][direction]),
                    "early_energy": float(item["early"][direction]), "late_energy": float(item["late"][direction])},
                    SPECTRUM_FIELDS)
        return {
            "objects": object_results, "decision": decision, "before": before,
            "observed_trace": observed_trace, "noise_trace": noise_trace,
            "corrected_trace": corrected_trace, "negative_trace": negative_trace,
            "negative_ratio": negative_trace / (negative_trace + corrected_trace) if negative_trace + corrected_trace else 0.0,
            "positive_count_min": min(int(torch.sum(item["corrected"].positive_eigenvalues > 0)) for item in object_results),
            "top1": top1, "top4": top4, "reliable": reliable, "selected": selected,
            "early_trace": sum(item["early_trace"] for item in object_results),
            "late_trace": sum(item["late_trace"] for item in object_results),
            "overlap": sum(item["overlap"] for item in object_results) / len(object_results),
            "single": sum(item["single"] for item in object_results) / len(object_results),
        }

    def _record_recovery(self, result, *, run, method, alpha, step, selected, old_residual_overlap,
                         reasons, terminal, started):
        decision = result["decision"]
        append_csv(self.stage_path, {
            "run": run, "method": method, "alpha": alpha, "stage": self.stage, "end_step": step,
            "r_available": decision["r_available"], "observed_trace": result["observed_trace"],
            "noise_trace": result["noise_trace"], "corrected_positive_trace": result["corrected_trace"],
            "negative_trace": result["negative_trace"], "negative_ratio": result["negative_ratio"],
            "positive_count_min": result["positive_count_min"], "top1_ratio": result["top1"],
            "top4_ratio": result["top4"], "k90": decision["k90"], "k95": decision["k95"],
            "k98": decision["k98"], "pre_temporal_k95": result["before"]["k95"],
            "selected_main_rank": selected, "residual_rank": self.config.residual_rank,
            "next_executed_rank": selected + self.config.residual_rank,
            "no_reliable_signal": not result["reliable"], "early_trace": result["early_trace"],
            "late_trace": result["late_trace"], "early_late_overlap": result["overlap"],
            "single_window_ratio": result["single"], "old_residual_overlap": old_residual_overlap,
            "factor_bytes": sum(item.bytes for history in self.history for item in history),
            "max_exact_error": max(self.exact_errors) if self.exact_errors else 0.0,
            "mean_exact_error": sum(self.exact_errors)/len(self.exact_errors) if self.exact_errors else 0.0,
            "recovery_seconds": time.time()-started, "gate_pass": not reasons,
            "gate_reasons": json.dumps(reasons), "terminal": terminal}, STAGE_FIELDS)
        append_jsonl(self.event_path, {"record_type": "stage_recovery", "run": run, "method": method,
                     "alpha": alpha, "stage": self.stage, "step": step, "decision": decision,
                     "selected_main_rank": selected, "reliable": result["reliable"], "gate_reasons": reasons})

    def _recover(self, step, terminal=False):
        started = time.time()
        if {len(items) for items in self.history} != {self.config.snapshots_per_stage}:
            raise RuntimeError("B4.2 stage does not have the preregistered snapshot count")
        errors = list(self.exact_errors)
        if errors and max(errors) >= self.config.reconstruction_gate:
            raise RuntimeError("B4.2 exact pre-Adam factor reconstruction gate failed")
        if self.config.is_common:
            selections = {}
            for short, branch, _, method, alpha in FORMAL_CONFIGS:
                result = self._analyse(self.history, method, alpha, run=short, step=step)
                fallback = not result["reliable"] or result["selected"] is None
                selected = self.config.probe_rank if fallback else int(result["selected"])
                main = ([basis.clone() for basis in self.current_bases] if fallback else
                        [item["basis"][:, :selected].contiguous() for item in result["objects"]])
                reasons = ["NO_RELIABLE_SIGNAL"] if fallback else []
                if selected + self.config.residual_rank > self.config.executed_rank_cap:
                    reasons.append("ENGINEERING_CAP_HIT")
                self._record_recovery(result, run=short, method=method, alpha=alpha, step=step,
                                      selected=selected, old_residual_overlap=0.0, reasons=reasons,
                                      terminal=False, started=started)
                selections[config_key(method, alpha)] = {
                    "short": short, "branch_id": branch, "method": method, "alpha": alpha,
                    "selected_main_rank": selected, "no_reliable_signal": fallback,
                    "main_bases": [basis.float().cpu() for basis in main], "decision": result["decision"]}
            path = self.output_dir / "common_selections.pt"
            torch.save({"stage": 0, "step": step, "selections": selections,
                        "final_probe_bases": [basis.float().cpu() for basis in self.current_bases]}, path)
            self.status, self.stop_requested = "COMMON_PREFIX_COMPLETE", True
            self.recoveries += 1
            return

        result = self._analyse(self.history, self.config.method, self.config.alpha,
                               run=self.config.branch_id.split("_")[0], step=step)
        fallback = not result["reliable"] or result["selected"] is None
        selected = self.current_main_rank if fallback else int(result["selected"])
        new_main = ([basis.clone() for basis in self.current_main_bases] if fallback else
                    [item["basis"][:, :selected].contiguous() for item in result["objects"]])
        old_residual_overlap = 0.0
        if self.current_residual_bases is not None:
            old_residual_overlap = sum(float(torch.sum((old.double().t() @ new.double()) ** 2) / new.shape[1])
                                       for old, new in zip(self.current_residual_bases, new_main)) / 72
        reasons = []
        if fallback:
            reasons.append("NO_RELIABLE_SIGNAL_FALLBACK")
        if selected + self.config.residual_rank > self.config.executed_rank_cap:
            reasons.append("ENGINEERING_CAP_HIT")
        fatal_reasons = [reason for reason in reasons if reason == "ENGINEERING_CAP_HIT"]
        self._record_recovery(result, run=self.config.branch_id.split("_")[0], method=self.config.method,
                              alpha=self.config.alpha, step=step, selected=selected,
                              old_residual_overlap=old_residual_overlap, reasons=fatal_reasons,
                              terminal=terminal, started=started)
        if fatal_reasons and not terminal:
            self.status, self.stop_requested = fatal_reasons[0], True
        elif not terminal:
            residual = [orthogonal_public_residual(main, self.config.residual_rank,
                        public_seed(self.config.projector_seed, self.stage + 1, index, "residual4"))[0].float()
                        for index, main in enumerate(new_main)]
            combined = [torch.cat([main, extra], 1) for main, extra in zip(new_main, residual)]
            audit = self._transport_and_configure(combined, selected, self.config.residual_rank,
                                                  f"stage{self.stage}_to_{self.stage+1}")
            old_median = statistics.median(self.recent_updates) if self.recent_updates else 0.0
            self.pending_transition = {"boundary": f"{step}->{step+1}", "old_rank": audit["old_rank"],
                                       "new_rank": audit["new_rank"], "old_update_median20": old_median,
                                       "old_loss": self.recent_losses[-1] if self.recent_losses else 0.0,
                                       "vmean_correct": audit["vmean_correct"]}
            self.current_main_bases, self.current_residual_bases = new_main, residual
        for index, basis in enumerate(new_main):
            append_csv(self.direction_path, {"stage": self.stage, "end_step": step, "object_index": index,
                       "selected_main_rank": selected, "basis_sha256": tensor_sha(basis),
                       "fallback": fallback}, ["stage", "end_step", "object_index", "selected_main_rank",
                                                 "basis_sha256", "fallback"])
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
            raise RuntimeError(f"B4.2 non-contiguous step {self.last_step}->{step}")
        self.last_step = step
        accountant = sum(int(count) for _, _, count in privacy_engine.accountant.history)
        noise = int(self.optimizer.noise_injection_count)
        if accountant != step or noise != step:
            raise RuntimeError(f"B4.2 privacy mismatch step={step}, noise={noise}, accountant={accountant}")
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
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()}, STEP_FIELDS)
        self.last_time = now
        self.recent_updates.append(update); self.recent_losses.append(loss)
        return self.stop_requested

    def checkpoint_payload(self):
        if not self.config.is_common or self.last_step != self.config.stage_length:
            raise RuntimeError("B4.2 controller checkpoint payload is only valid at common step40")
        return {
            "selector_input": "post_noise_pre_adam_exact_factors",
            "contains_prenoise_private_value": False,
            "snapshot_count": self.snapshots,
            "histories": [[item.cpu_payload() for item in history] for history in self.history],
            "common_selection_path": str((self.output_dir / "common_selections.pt").resolve()),
        }

    def finalize(self, privacy_engine):
        accountant = sum(int(count) for _, _, count in privacy_engine.accountant.history)
        noise = int(self.optimizer.noise_injection_count)
        if accountant != noise or accountant != self.last_step:
            raise RuntimeError("B4.2 final privacy counts disagree")
        if self.status == "RUNNING":
            self.status = "COMPLETE" if self.last_step == self.config.max_steps else "STOPPED_EARLY"
        summary = {"branch_id": self.config.branch_id, "mode": self.config.mode, "method": self.config.method,
                   "alpha": self.config.alpha, "status": self.status, "logical_steps": self.last_step,
                   "noise_injections": noise, "accountant_steps": accountant, "snapshots": self.snapshots,
                   "recoveries": self.recoveries, "transitions": self.transitions,
                   "final_main_rank": self.current_main_rank, "final_residual_rank": self.current_residual_rank,
                   "final_executed_rank": self.current_rank, "max_history_bytes": self.max_history_bytes,
                   "wall_seconds": time.time()-self.start_time,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "privacy_history": privacy_engine.accountant.history,
                   "selector_extra_private_queries": 0, "selector_extra_gaussian_mechanisms": 0,
                   "preadam_capture_count": int(self.optimizer.b42_preadam_capture_count),
                   "coordinate_noise_std": self.config.coordinate_noise_std, "tau_squared": self.config.tau_squared}
        self.summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        return summary
