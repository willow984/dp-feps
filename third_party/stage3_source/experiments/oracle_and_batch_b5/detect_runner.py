"""Phase D controller: 20 logical steps, one pre-Adam snapshot per step, fixed carrier,
then the window detection statistics (document section 4).

This is a measurement run: no accuracy judgement, no carrier refresh.  Every run here is
PRIVACY_INVALID_DIAGNOSTIC because it records pre-noise scalar norms and a clean top-k
reference for true-positive verification.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from experiments.private_adam_basis_b4.recovery import public_orthonormal_basis
from experiments.private_adam_basis_b41.exact_factors import exact_reconstruction_error
from experiments.private_preadam_denoise_b42.preadam_snapshot import make_snapshot

from .clean_diagnostics import (
    clean_scalar_record, observed_overlap, random_overlap_null, snr_summary,
)
from .common import (
    PhaseControllerBase, append_csv, append_jsonl, batch_identity, public_seed, tensor_sha,
)
from .config import B5Config
from .h0_quantiles import exceedance_rate, h0_reference, quantiles
from .noise_floor_b5 import (
    classes_from_manifest, expected_noise_trace, global_top_energy, object_dimensions,
    spectral_flatness, validate_noise_floor, window_geometry,
)
from .oracle_directions import OracleEstimator, carrier_dimension, nonrank_dimension

SNAPSHOT_FIELDS = [
    "run_id", "step", "object_index", "parameter_name", "side", "actual_rank",
    "saved_rank", "factor_bytes", "noise_std", "nonrank_dimension", "source",
    "contains_prenoise", "reconstruction_error", "factor_sha256",
]
CLEAN_FIELDS = ["run_id", "step", "object_index", "parameter_name", "clean_norm"]
CLEAN_GLOBAL_FIELDS = [
    "run_id", "step", "divisor", "global_clean_norm", "global_projected_clean_norm",
]
DETECTION_FIELDS = [
    "run_id", "logical_batch", "sigma", "coordinate_noise_std_nu", "window", "step_low",
    "step_high", "snapshots", "observed_trace", "noise_trace", "analytic_noise_trace_check",
    "corrected_positive_trace", "corrected_positive_trace_ratio", "negative_ratio",
    "spectral_flatness", "top1_energy", "top4_energy", "top16_energy",
    "h0_top4_q95", "h0_top4_q99", "statistical_detection",
    "clean_overlap_mean", "random_overlap_q99", "random_overlap_mean",
    "true_detection", "clean_reference_source", "clean_reference_step",
    "noise_floor_gates_pass", "analysis_seconds",
]
H0_FIELDS = [
    "run_id", "window", "statistic", "replicates", "snapshots", "rank",
    "coordinate_noise_std_nu", "mean", "std", "q95", "q99", "max",
]


class DetectionController(PhaseControllerBase):
    def __init__(self, config: B5Config, model, optimizer, manifest):
        super().__init__(config, model, optimizer, manifest)
        if not config.is_phase_d:
            raise RuntimeError("DetectionController only serves phase D")
        self.estimator = OracleEstimator(
            manifest=self.manifest, entries=self.entries, rank=config.rank,
            spectrum_length=config.spectrum_length,
            full_parameter_signature=config.full_parameter_signature,
        )
        self.snapshot_path = self.output_dir / "snapshot_manifest.csv"
        self.clean_path = self.output_dir / "clean_scalars.csv"
        self.clean_global_path = self.output_dir / "clean_scalars_global.csv"
        self.detection_path = self.output_dir / "detection_summary.csv"
        self.h0_path = self.output_dir / "h0_quantiles.csv"
        self.history: List[List] = [[] for _ in range(len(self.manifest))]
        self.snapshot_steps: List[int] = []
        self.clean_records: List[Dict] = []
        self.exact_errors: List[float] = []
        self.clean_references: Dict[str, Dict] = {}
        self.pending_clean_window: Optional[str] = None
        self.carrier_installed = False
        self.order_digest = hashlib.sha256()
        self.batch_count = 0
        self.first_batch_ids: List[str] = []
        # Geometry is read off the live manifest, not hardcoded, so the H0 simulation and
        # the noise-floor gates always describe the objects this run actually projects.
        self.object_classes = classes_from_manifest(self.manifest, self.estimator.sides)
        self.dimensions = [
            nonrank_dimension(record["shape"], side)
            for record, side in zip(self.manifest, self.estimator.sides)
        ]
        self.total_nonrank = int(sum(self.dimensions))

    # ---- data-order audit ---------------------------------------------
    def note_batch(self, inputs):
        identity = batch_identity(inputs)
        self.order_digest.update(bytes.fromhex(identity))
        self.batch_count += 1
        if len(self.first_batch_ids) < 32:
            self.first_batch_ids.append(identity)

    # ---- carrier -------------------------------------------------------
    def _fixed_bases(self):
        return [
            public_orthonormal_basis(
                carrier_dimension(record["shape"], side), self.config.rank,
                public_seed(self.config.projector_seed, 0, index, "detect16"),
            ).float()
            for index, (record, side) in enumerate(zip(self.manifest, self.estimator.sides))
        ]

    def window_label(self, index: int) -> str:
        return f"W{index + 1}"

    def maybe_refresh(self, *, global_step, first_inputs, context) -> bool:
        acted = False
        if not self.carrier_installed:
            if int(global_step) != 0:
                raise RuntimeError("B5 phase D must install its carrier before step 1")
            install = self.install_bases(self._fixed_bases(), label="frozen_carrier")
            self.carrier_installed = True
            append_jsonl(self.event_path, {
                "record_type": "carrier_installed", "install": install,
                "carrier": "public orthonormal, seed-derived, frozen for the whole run",
            })
            acted = True
        if self.pending_clean_window is not None:
            batches = self._gather_logical_batch(first_inputs, context)
            self._record_clean_reference(self.pending_clean_window, batches,
                                         source="next_logical_batch",
                                         step=int(global_step) + 1, context=context)
            self.pending_clean_window = None
            acted = True
        return acted

    # ---- clean reference ------------------------------------------------
    def _gather_logical_batch(self, first_inputs, context):
        needed = context.accumulation - 1
        peeked = context.step_iterator.peek(needed) if needed else []
        if len(peeked) != needed:
            raise RuntimeError(
                f"B5 clean reference: only {len(peeked)}/{needed} look-ahead batches available"
            )
        return [first_inputs] + [item[1] for item in peeked]

    def _next_logical_batch_after_training(self, context):
        """The logical batch step max_steps+1 would have consumed.

        For B=1024 one logical step is a whole epoch, so the current epoch iterator is
        exactly exhausted at the end of training; the batches step 21 would have used are
        then the first ``accumulation`` batches of a fresh epoch iterator.
        """
        wanted = context.accumulation
        peeked = context.step_iterator.peek(wanted) if context.step_iterator is not None else []
        if len(peeked) == wanted:
            return [item[1] for item in peeked], "next_logical_batch"
        fresh = iter(context.train_dataloader)
        batches = []
        for _ in range(wanted):
            batches.append(next(fresh))
        return batches, "next_epoch_first_logical_batch"

    def _record_clean_reference(self, window, batches, *, source, step, context):
        started = time.time()
        directions, audit, extras = self.estimator.estimate(
            model=context.model, optimizer=context.optimizer, batches=batches,
            loss_fn=context.loss_fn, generators=context.generators,
            rank=self.config.top_k_detect,
        )
        del extras
        self.clean_references[window] = {
            "frames": [item.basis.clone() for item in directions],
            "source": source,
            "step": int(step),
            "audit": audit,
            "k90_mean": statistics.fmean([item.k90 for item in directions]),
            "k99_mean": statistics.fmean([item.k99 for item in directions]),
            "seconds": time.time() - started,
        }
        append_jsonl(self.event_path, {
            "record_type": "clean_reference", "window": window, "source": source,
            "step": int(step), "top_k": self.config.top_k_detect,
            "isolation_audit": audit, "clean_gradient_vector_persisted": False,
        })

    # ---- snapshots -------------------------------------------------------
    def _capture(self, step):
        raw = self.optimizer.last_b42_preadam_factors
        if raw is None or len(raw) != len(self.manifest):
            raise RuntimeError("B5 snapshot lacks one post-noise/pre-Adam factor per object")
        audit_this_step = step in {1, self.config.max_steps}
        for index, value in enumerate(raw):
            if int(value["optimizer_step"]) != step:
                raise RuntimeError("B5 pre-Adam factor step mismatch")
            expected_nu = self.config.nu
            if abs(float(value["noise_std_after_mean"]) - expected_nu) > 1e-12:
                raise RuntimeError(
                    f"B5 snapshot nu={value['noise_std_after_mean']} != expected "
                    f"sigma*C/physical_batch={expected_nu}"
                )
            item = make_snapshot(value, self.config.exact_relative_tolerance)
            error = exact_reconstruction_error(value, item.factor) if audit_this_step else None
            if error is not None:
                self.exact_errors.append(error)
                if error >= self.config.reconstruction_gate:
                    raise RuntimeError("B5 exact pre-Adam factor reconstruction gate failed")
            self.history[index].append(item)
            append_csv(self.snapshot_path, {
                "run_id": self.config.run_id, "step": step, "object_index": index,
                "parameter_name": self.manifest[index]["parameter_name"],
                "side": item.factor.side, "actual_rank": item.factor.original_rank,
                "saved_rank": item.factor.retained_rank, "factor_bytes": item.bytes,
                "noise_std": item.noise_std, "nonrank_dimension": item.nonrank_dimension,
                "source": item.source, "contains_prenoise": False,
                "reconstruction_error": "" if error is None else error,
                "factor_sha256": tensor_sha(item.factor.left_vectors, item.factor.singular_values,
                                            item.factor.right_vectors, item.carrier_basis),
            }, SNAPSHOT_FIELDS)
        self.snapshot_steps.append(step)

    def _capture_clean(self, step):
        raw = self.optimizer.last_b5_clean_scalars
        if raw is None:
            raise RuntimeError("B5 phase D expected clean scalar norms at every step")
        record = clean_scalar_record(raw)
        if record["objects"] != len(self.manifest):
            raise RuntimeError("B5 clean scalars did not cover every projected object")
        self.clean_records.append(record)
        append_csv(self.clean_global_path, {
            "run_id": self.config.run_id, "step": step, "divisor": record["divisor"],
            "global_clean_norm": record["global_clean_norm"],
            "global_projected_clean_norm": record["global_projected_clean_norm"],
        }, CLEAN_GLOBAL_FIELDS)
        for index, value in enumerate(record["per_object_clean_norm"]):
            append_csv(self.clean_path, {
                "run_id": self.config.run_id, "step": step, "object_index": index,
                "parameter_name": self.manifest[index]["parameter_name"], "clean_norm": value,
            }, CLEAN_FIELDS)
        return record["global_clean_norm"]

    # ---- per-step ---------------------------------------------------------
    def on_step(self, *, step, loss, scheduler, privacy_engine, context=None) -> bool:
        step = int(step)
        if step != self.last_step + 1:
            raise RuntimeError(f"B5 non-contiguous step {self.last_step}->{step}")
        self.last_step = step
        self._audit_privacy(step, privacy_engine)
        snapshot = self.should_capture(step)
        if snapshot:
            self._capture(step)
        clean_norm = self._capture_clean(step) if self.config.clean_diagnostic else None
        for index, (low, high) in enumerate(self.config.windows):
            if step == high and step < self.config.max_steps:
                self.pending_clean_window = self.window_label(index)
        update = float(self.original.last_projected_parameter_update_l2 or 0.0)
        if not torch.isfinite(torch.tensor(update)) or not torch.isfinite(torch.tensor(float(loss))):
            self.status, self.stop_requested = "NON_FINITE_STOP", True
        self._log_step(step=step, loss=loss, refresh=False, snapshot=snapshot,
                       boundary="", clean_global_norm=clean_norm)
        return self.stop_requested

    # ---- analysis ----------------------------------------------------------
    def _analyse_window(self, index, low, high, gates):
        started = time.time()
        window = self.window_label(index)
        selected = [
            [item for item, step in zip(history, self.snapshot_steps) if low <= step <= high]
            for history in self.history
        ]
        counts = {len(items) for items in selected}
        expected = high - low + 1
        if counts != {expected}:
            raise RuntimeError(f"B5 window {window} has snapshot counts {counts}, expected {expected}")
        corrected_list = window_geometry(selected, alpha=self.config.alpha)
        stats = global_top_energy(corrected_list)
        flatness = spectral_flatness(corrected_list)
        analytic_check = expected_noise_trace(self.config.nu, self.config.rank, expected,
                                              self.total_nonrank)

        h0_summary, h0_sample = h0_reference(
            dimensions=self.dimensions, nu=self.config.nu, snapshots=expected,
            rank=self.config.rank, replicates=self.config.h0_replicates,
            alpha=self.config.alpha, label=f"{self.config.run_id}|{window}",
        )
        h0_summary["run_id"] = self.config.run_id
        h0_summary["window"] = window
        for statistic in ("top1_energy", "top4_energy", "top16_energy",
                          "corrected_positive_trace", "top4_ratio"):
            append_csv(self.h0_path, {
                "run_id": self.config.run_id, "window": window, "statistic": statistic,
                "replicates": self.config.h0_replicates, "snapshots": expected,
                "rank": self.config.rank, "coordinate_noise_std_nu": self.config.nu,
                "mean": h0_summary[f"{statistic}_mean"], "std": h0_summary[f"{statistic}_std"],
                "q95": h0_summary[f"{statistic}_q95"], "q99": h0_summary[f"{statistic}_q99"],
                "max": h0_summary[f"{statistic}_max"],
            }, H0_FIELDS)

        q95 = h0_summary["top4_energy_q95"]
        q99 = h0_summary["top4_energy_q99"]
        statistical = bool(stats["top4_energy"] > q99)

        reference = self.clean_references.get(window)
        overlap_mean = random_q99 = random_mean = ""
        true_detection = False
        if reference is not None:
            overlap = observed_overlap(corrected_list, reference["frames"], self.config.top_k_detect)
            overlap_mean = overlap["mean_overlap"]
            null = random_overlap_null(
                overlap["references"], rank=self.config.rank, top_k=self.config.top_k_detect,
                draws=self.config.random_overlap_draws,
                seed=public_seed(self.config.projector_seed, index, 0, f"nulloverlap|{window}"),
            )
            null_stats = quantiles(null)
            random_q99 = null_stats["q99"]
            random_mean = null_stats["mean"]
            true_detection = bool(statistical and overlap_mean > random_q99)

        row = {
            "run_id": self.config.run_id, "logical_batch": self.config.logical_batch,
            "sigma": self.config.noise_multiplier, "coordinate_noise_std_nu": self.config.nu,
            "window": window, "step_low": low, "step_high": high, "snapshots": expected,
            "observed_trace": stats["observed_trace"], "noise_trace": stats["noise_trace"],
            "analytic_noise_trace_check": analytic_check,
            "corrected_positive_trace": stats["corrected_positive_trace"],
            "corrected_positive_trace_ratio": stats["corrected_positive_trace_ratio"],
            "negative_ratio": stats["negative_ratio"], "spectral_flatness": flatness,
            "top1_energy": stats["top1_energy"], "top4_energy": stats["top4_energy"],
            "top16_energy": stats["top16_energy"],
            "h0_top4_q95": q95, "h0_top4_q99": q99, "statistical_detection": statistical,
            "clean_overlap_mean": overlap_mean, "random_overlap_q99": random_q99,
            "random_overlap_mean": random_mean, "true_detection": true_detection,
            "clean_reference_source": reference["source"] if reference else "MISSING",
            "clean_reference_step": reference["step"] if reference else "",
            "noise_floor_gates_pass": gates["all_gates_pass"],
            "analysis_seconds": time.time() - started,
        }
        append_csv(self.detection_path, row, DETECTION_FIELDS)
        append_jsonl(self.event_path, {"record_type": "window_detection", **row,
                                       "h0": h0_summary})
        return row, h0_summary

    def finalize(self, privacy_engine, context=None):
        if self.pending_clean_window is not None and context is not None:
            batches, source = self._next_logical_batch_after_training(context)
            self._record_clean_reference(self.pending_clean_window, batches, source=source,
                                         step=self.last_step + 1, context=context)
            self.pending_clean_window = None
        # Last window ends at max_steps, so its reference is always taken here.
        last_index = len(self.config.windows) - 1
        last_label = self.window_label(last_index)
        if last_label not in self.clean_references and context is not None:
            batches, source = self._next_logical_batch_after_training(context)
            self._record_clean_reference(last_label, batches, source=source,
                                         step=self.last_step + 1, context=context)

        gates = validate_noise_floor(
            nu=self.config.nu, rank=self.config.rank,
            label=self.config.run_id, output_dir=self.output_dir / "noise_floor",
            samples=2048,
            linearity_gate=self.config.linearity_gate,
            montecarlo_gate=self.config.montecarlo_gate,
            classes=self.object_classes,
        )
        if not gates["all_gates_pass"]:
            self.status = "NOISE_FLOOR_GATE_FAILED"

        rows = []
        for index, (low, high) in enumerate(self.config.windows):
            row, _ = self._analyse_window(index, low, high, gates)
            rows.append(row)

        summary = self.base_summary(privacy_engine)
        summary.update({
            "phase": "D",
            "snapshots": len(self.snapshot_steps),
            "snapshot_steps": self.snapshot_steps,
            "max_exact_reconstruction_error": max(self.exact_errors) if self.exact_errors else 0.0,
            "noise_floor_gates": gates,
            "detection_rows": rows,
            "clean_reference_sources": {
                key: {"source": value["source"], "step": value["step"],
                      "k90_mean": value["k90_mean"], "k99_mean": value["k99_mean"]}
                for key, value in self.clean_references.items()
            },
            "clean_scalar_snr": snr_summary(
                self.clean_records, nu=self.config.nu, rank=self.config.rank,
                total_nonrank=self.total_nonrank,
            ),
            "clean_gradient_vector_persisted": False,
            "consumed_physical_batches": self.batch_count,
            "consumed_batch_order_sha256": self.order_digest.hexdigest(),
            "first_batch_ids": self.first_batch_ids,
        })
        return self.write_summary(summary)
