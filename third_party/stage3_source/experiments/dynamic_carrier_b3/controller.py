import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch

from .carrier_layout import audit_layout
from .config import B3Config
from .cost_selector import select_directions
from .result_writer import append_csv, append_jsonl
from .signal_estimator import PrivateStageHistory
from .state_transport import transport_tensor


STEP_FIELDS = [
    "step", "cycle", "stage", "active_rank", "exploration_rank", "executed_rank",
    "carrier_coordinates", "loss", "clipped_carrier_norm", "noisy_carrier_norm",
    "projected_update_norm", "learning_rate", "noise_count", "accountant_steps",
    "wall_seconds", "peak_allocated_bytes", "peak_reserved_bytes", "stage_boundary",
    "library_refresh", "direction_domain", "candidate_ids_sha256",
]

DIRECTION_FIELDS = [
    "stage", "end_step", "direction_domain", "direction_id", "raw_signal",
    "clipped_signal", "noise_cost", "pair_mean_energy", "selected",
]

STAGE_FIELDS = [
    "stage", "end_step", "direction_domain", "old_active_rank", "executed_rank",
    "selected_rank", "next_exploration_rank", "next_executed_rank", "signal_rank_98",
    "signal_rank_99", "selector_seconds", "library_refresh", "transition_applied",
    "objective_by_rank", "selected_ids", "next_candidate_ids",
]


def _ids_sha256(values: Iterable[int]) -> str:
    payload = ",".join(str(int(value)) for value in values).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


class DynamicCarrierController:
    """Post-processing controller with no clean-gradient or data-loader access."""

    def __init__(self, config: B3Config, model, optimizer, manifest):
        config.validate()
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.original = optimizer.original_optimizer
        self.layout = audit_layout(manifest)
        if self.layout["projected_objects"] != 72:
            raise RuntimeError("B3 requires exactly 72 projected matrix weights")
        if self.layout["projected_parameters"] != 84_934_656:
            raise RuntimeError("Projected parameter count changed from the audited RoBERTa-base layout")
        if self.layout["coordinates_per_direction"] != 110_592:
            raise RuntimeError("Per-direction carrier coordinate count changed")
        if config.engineering_cap > self.layout["structural_cap"]:
            raise RuntimeError("Engineering cap exceeds the audited structural rank cap")

        self.active_ids = list(range(8)) if config.mode == "dynamic" else list(range(config.engineering_cap))
        self.exploration_ids = list(range(8, 16)) if config.mode == "dynamic" else []
        self.candidate_ids = self.active_ids + self.exploration_ids
        self.direction_domain = 0
        self.stage = 1
        self.start_time = time.time()
        self.decisions = 0
        self.refreshes = 0
        self.transitions = 0
        self._last_step = 0
        self._configure_projectors(self.candidate_ids, force=True)
        self.history = PrivateStageHistory(self.candidate_ids, self.layout["coordinates_per_direction"])
        self.original.capture_b3_direction_stats = True
        self.original.reset_b3_private_history()

        formal_dir = config.result_dir / ("formal" if config.max_steps == 200 else "smoke")
        if config.mode == "preflight":
            formal_dir = config.result_dir / "preflight" / f"rank{config.engineering_cap}"
        self.output_dir = formal_dir
        self.step_path = formal_dir / "step_metrics.csv"
        self.direction_path = formal_dir / "direction_scores.csv"
        self.stage_path = formal_dir / "stage_decisions.csv"
        self.event_path = formal_dir / "controller_events.jsonl"
        self.summary_path = formal_dir / "controller_summary.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        initial = {
            "record_type": "controller_initialized",
            "mode": config.mode,
            "config": {**asdict(config), "result_dir": str(config.result_dir)},
            "layout": self.layout,
            "active_ids": self.active_ids,
            "exploration_ids": self.exploration_ids,
            "candidate_ids": self.candidate_ids,
            "tau_squared": config.tau_squared,
            "selector_input": "post_clipping_post_noise_logical_batch_divided_projected_gradient",
            "clean_gradient_access": False,
        }
        append_jsonl(self.event_path, initial)

    def _projected_entries(self):
        for group in self.original.param_groups:
            if "rank" not in group:
                continue
            for parameter in group["params"]:
                yield group, parameter, self.original.state[parameter]

    def _configure_projectors(self, direction_ids: List[int], force: bool = False) -> None:
        expected = len(direction_ids)
        count = 0
        for group, _, state in self._projected_entries():
            projector = state.get("projector")
            if projector is None:
                raise RuntimeError("Projected optimizer state has no projector")
            if not force and projector.proj_matrix is not None:
                raise RuntimeError("Cannot change B3 directions while a matrix is materialized")
            projector.configure_direction_bank(
                direction_ids=direction_ids,
                bank_domain=self.direction_domain,
                bank_capacity=self.config.engineering_cap,
            )
            group["rank"] = expected
            count += 1
        if count != 72:
            raise RuntimeError(f"Configured {count} projectors instead of 72")

    def _transport_optimizer_state(self, next_ids: List[int], *, force_all_new: bool) -> Dict[str, object]:
        old_ids = list(self.candidate_ids)
        if any(parameter.grad is not None or parameter.proj_grad is not None or parameter.summed_grad is not None for parameter in self.optimizer.params):
            raise RuntimeError("B3 transport encountered uncleared gradient state")
        audits = []
        projected_steps = set()
        for group, parameter, state in self._projected_entries():
            projected_steps.add(int(state.get("step", 0)))
            record = {"shape": list(parameter.shape)}
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key not in state:
                    continue
                state[key], audit = transport_tensor(
                    state[key],
                    old_ids,
                    next_ids,
                    state_key=key,
                    force_all_new=force_all_new,
                    # DPAdamW normalizes every projected gradient/state to
                    # (non-rank dimension, rank).  Passing the invariant
                    # explicitly is essential when both dimensions equal the
                    # structural cap (for RoBERTa, 768 x 768).
                    rank_axis=-1,
                )
                record[key] = asdict(audit)
            audits.append(record)
        if len(audits) != 72:
            raise RuntimeError("B3 state transport did not cover 72 projected parameters")
        if len(projected_steps) != 1:
            raise RuntimeError(f"Projected optimizer steps disagree: {sorted(projected_steps)}")
        self._configure_projectors(next_ids)
        self.original.reset_b3_private_history()
        return {
            "projected_parameters": len(audits),
            "optimizer_step": next(iter(projected_steps)),
            "force_all_new": force_all_new,
            "retained_exact": all(
                item.get("exp_avg", {}).get("retained_exact", True)
                and item.get("exp_avg_sq", {}).get("retained_exact", True)
                for item in audits
            ),
            "new_m_zero": all(item.get("exp_avg", {}).get("new_m_zero") in (None, True) for item in audits),
            "new_v_nonnegative": all(item.get("exp_avg_sq", {}).get("new_v_nonnegative") in (None, True) for item in audits),
        }

    def _exploration(self, active_ids: List[int], old_candidate: List[int]) -> List[int]:
        count = min(len(active_ids), self.config.engineering_cap - len(active_ids))
        if count == 0:
            return []
        dropped_now = set(old_candidate) - set(active_ids)
        eligible = [
            direction_id for direction_id in range(self.config.engineering_cap)
            if direction_id not in set(active_ids) and direction_id not in dropped_now
        ]
        if len(eligible) < count:
            raise RuntimeError("Direction bank cannot supply exploration without same-cycle reintroduction")
        return eligible[:count]

    def on_step(self, *, step: int, loss: float, scheduler, privacy_engine) -> None:
        if step != self._last_step + 1:
            raise RuntimeError(f"B3 logical steps are not contiguous: previous={self._last_step}, current={step}")
        self._last_step = step
        stats = self.original.last_b3_direction_stats
        if stats is None:
            raise RuntimeError("Optimizer did not expose post-noise B3 direction statistics")
        if int(stats["projected_parameters"]) != 72:
            raise RuntimeError("Post-noise statistics did not cover 72 projectors")
        if int(stats["coordinates_per_direction"]) != self.layout["coordinates_per_direction"]:
            raise RuntimeError("Post-noise coordinate count disagrees with the layout audit")
        self.history.add_step(stats)
        history_steps = sum(int(count) for _, _, count in privacy_engine.accountant.history)
        noise_count = int(self.optimizer.noise_injection_count)
        if history_steps != step or noise_count != step:
            raise RuntimeError(
                f"Privacy event mismatch at step {step}: accountant={history_steps}, noise={noise_count}"
            )
        boundary = self.config.mode == "dynamic" and step % self.config.stage_length == 0
        refresh = boundary and step == self.config.refresh_step
        update_norm = self.original.last_projected_parameter_update_l2
        row = {
            "step": step,
            "cycle": 1 if step <= self.config.refresh_step else 2,
            "stage": self.stage,
            "active_rank": len(self.active_ids),
            "exploration_rank": len(self.exploration_ids),
            "executed_rank": len(self.candidate_ids),
            "carrier_coordinates": len(self.candidate_ids) * self.layout["coordinates_per_direction"],
            "loss": float(loss),
            "clipped_carrier_norm": "not_exposed_to_controller",
            "noisy_carrier_norm": float(stats["noisy_projected_grad_l2"]),
            "projected_update_norm": "" if update_norm is None else float(update_norm),
            "learning_rate": float(scheduler.get_last_lr()[0]),
            "noise_count": noise_count,
            "accountant_steps": history_steps,
            "wall_seconds": time.time() - self.start_time,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "stage_boundary": boundary,
            "library_refresh": refresh,
            "direction_domain": self.direction_domain,
            "candidate_ids_sha256": _ids_sha256(self.candidate_ids),
        }
        append_csv(self.step_path, row, STEP_FIELDS)
        if boundary:
            self._decide(step)

    def _decide(self, step: int) -> None:
        decision_start = time.time()
        scores = self.history.scores(self.config.tau_squared)
        decision = select_directions(
            scores,
            old_active_rank=len(self.active_ids),
            engineering_cap=self.config.engineering_cap,
            min_rank=self.config.min_rank,
            granularity=self.config.granularity,
            selector_lambda=self.config.selector_lambda,
        )
        self.decisions += 1
        for item in scores:
            append_csv(
                self.direction_path,
                {
                    "stage": self.stage,
                    "end_step": step,
                    "direction_domain": self.direction_domain,
                    "direction_id": item.direction_id,
                    "raw_signal": item.raw_signal,
                    "clipped_signal": item.clipped_signal,
                    "noise_cost": item.noise_cost,
                    "pair_mean_energy": item.pair_mean_energy,
                    "selected": item.direction_id in set(decision.selected_ids),
                },
                DIRECTION_FIELDS,
            )

        # Only the registered formal stage-10 decision is diagnostic-only.  The
        # 20-step smoke intentionally applies its one transition so the real
        # state-transport path is exercised before the formal launch.
        terminal = self.config.max_steps == 200 and step >= self.config.max_steps
        refresh = step == self.config.refresh_step and not terminal
        transition_audit: Optional[Dict[str, object]] = None
        next_active = list(decision.selected_ids)
        if refresh:
            self.direction_domain += 1
            next_active = list(range(decision.selected_rank))
            next_exploration = list(
                range(decision.selected_rank, min(2 * decision.selected_rank, self.config.engineering_cap))
            )
            next_candidate = next_active + next_exploration
            transition_audit = self._transport_optimizer_state(next_candidate, force_all_new=True)
            self.refreshes += 1
            self.transitions += 1
        elif not terminal:
            next_exploration = self._exploration(next_active, self.candidate_ids)
            next_candidate = next_active + next_exploration
            transition_audit = self._transport_optimizer_state(next_candidate, force_all_new=False)
            self.transitions += 1
        else:
            next_exploration = list(self.exploration_ids)
            next_candidate = list(self.candidate_ids)

        selector_seconds = time.time() - decision_start
        stage_row = {
            "stage": self.stage,
            "end_step": step,
            "direction_domain": self.direction_domain - int(refresh),
            "old_active_rank": len(self.active_ids),
            "executed_rank": len(self.candidate_ids),
            "selected_rank": decision.selected_rank,
            "next_exploration_rank": len(next_exploration),
            "next_executed_rank": len(next_candidate),
            "signal_rank_98": decision.signal_rank_98,
            "signal_rank_99": decision.signal_rank_99,
            "selector_seconds": selector_seconds,
            "library_refresh": refresh,
            "transition_applied": not terminal,
            "objective_by_rank": json.dumps(decision.objective_by_rank, sort_keys=True),
            "selected_ids": json.dumps(next_active),
            "next_candidate_ids": json.dumps(next_candidate),
        }
        append_csv(self.stage_path, stage_row, STAGE_FIELDS)
        append_jsonl(
            self.event_path,
            {
                "record_type": "stage_decision",
                **stage_row,
                "tau_squared": self.config.tau_squared,
                "coordinates_per_direction": self.layout["coordinates_per_direction"],
                "transition_audit": transition_audit,
                "selector_input": "optimizer_received_post_noise_projected_gradient",
            },
        )
        if not terminal:
            self.active_ids = next_active
            self.exploration_ids = next_exploration
            self.candidate_ids = next_candidate
            self.stage += 1
            self.history = PrivateStageHistory(self.candidate_ids, self.layout["coordinates_per_direction"])

    def finalize(self, privacy_engine) -> Dict[str, object]:
        expected_decisions = self.config.max_steps // self.config.stage_length if self.config.mode == "dynamic" else 0
        if self._last_step != self.config.max_steps:
            raise RuntimeError(f"B3 ended at {self._last_step}, expected {self.config.max_steps}")
        if self.config.mode == "dynamic" and self.decisions != expected_decisions:
            raise RuntimeError(f"B3 made {self.decisions} decisions, expected {expected_decisions}")
        accountant_steps = sum(int(count) for _, _, count in privacy_engine.accountant.history)
        summary = {
            "status": "controller_complete",
            "mode": self.config.mode,
            "logical_steps": self._last_step,
            "noise_injections": int(self.optimizer.noise_injection_count),
            "accountant_steps": accountant_steps,
            "decisions": self.decisions,
            "transitions": self.transitions,
            "library_refreshes": self.refreshes,
            "final_active_rank": len(self.active_ids),
            "final_executed_rank": len(self.candidate_ids),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "wall_seconds": time.time() - self.start_time,
            "privacy_history": privacy_engine.accountant.history,
            "tau_squared": self.config.tau_squared,
        }
        if not (accountant_steps == self._last_step == int(self.optimizer.noise_injection_count)):
            raise RuntimeError("Final privacy/noise/update counts disagree")
        self.summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        append_jsonl(self.event_path, {"record_type": "controller_finalized", **summary})
        return summary
