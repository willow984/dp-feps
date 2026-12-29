"""Analytic Gaussian noise floor for B5, re-parameterised per (logical batch, sigma).

Everything numerical is reused from B4.2 (`analytic_noise_floor.py`); this module only
supplies the B5 geometry (rank 16, the three object classes of RoBERTa-base) and the
run-specific nu, and runs the three preregistered gates:

  linearity gate : max relative error of the carrier map < 1e-6
  unit gate      : the nu recorded in the live snapshots equals sigma * C / physical_batch
                   and the analytic trace equals snapshots * rank * sum(nonrank) * nu^2
  Monte Carlo    : relative trace error and eigen-curve error both < 3%

AUDIT F1: nu = sigma * C / physical_batch (= /4), NOT sigma * C / logical_batch.
It therefore does not change with B on the fixed-sigma arm; only the signal grows with B.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from experiments.private_preadam_denoise_b42.analytic_noise_floor import (
    analytic_noise_trace, build_gram_geometry, correct_geometry, linearity_error, noise_seed,
)
from experiments.private_preadam_denoise_b42.validate_noise_floor import monte_carlo_case

# (label, side, nonrank_dimension, count) for RoBERTa-base under proj_type="std".
B5_OBJECT_CLASSES = (
    ("right_768", "right", 768, 48),
    ("right_3072", "right", 3072, 12),
    ("left_3072", "left", 3072, 12),
)
TOTAL_NONRANK = sum(dimension * count for _, _, dimension, count in B5_OBJECT_CLASSES)  # 110592

# Monte Carlo resolution floor: the sample covariance is built from samples*dimension
# rows, so tiny objects need more draws to keep the eigen-curve error under 3%.
MIN_MONTE_CARLO_ROWS = 1 << 21
MAX_MONTE_CARLO_SAMPLES = 16384


def object_dimensions(classes=B5_OBJECT_CLASSES) -> List[int]:
    dimensions = []
    for _, _, dimension, count in classes:
        dimensions.extend([dimension] * count)
    return dimensions


def classes_from_manifest(manifest, sides):
    """Group the projected objects into (label, side, nonrank_dimension, count) classes."""
    from .oracle_directions import nonrank_dimension as _nonrank
    counts = {}
    for record, side in zip(manifest, sides):
        key = (side, int(_nonrank(record["shape"], side)))
        counts[key] = counts.get(key, 0) + 1
    return tuple(
        (f"{side}_{dimension}", side, dimension, count)
        for (side, dimension), count in sorted(counts.items())
    )


def coordinate_noise_std(noise_multiplier: float, clip_threshold: float, physical_batch: int) -> float:
    """The one true nu (audit F1)."""
    return float(noise_multiplier) * float(clip_threshold) / float(physical_batch)


def expected_noise_trace(nu: float, rank: int, snapshots: int,
                         total_nonrank: int = TOTAL_NONRANK) -> float:
    """Global analytic noise trace over all projected objects for one window."""
    return float(snapshots) * int(rank) * int(total_nonrank) * float(nu) ** 2


def validate_noise_floor(*, nu: float, rank: int, label: str, output_dir: Path,
                         samples: int = 2048, linearity_gate: float = 1e-6,
                         montecarlo_gate: float = 0.03, device: str = None,
                         classes=B5_OBJECT_CLASSES) -> Dict:
    """Run the three gates for one (B, sigma) configuration."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    rows = []
    for case_label, side, dimension, _count in classes:
        # The eigen-curve gate resolves a rank x rank covariance built from
        # samples * dimension rows, so small objects need proportionally more draws.
        # Never fewer than the preregistered 2048.
        effective = min(max(int(samples), -(-MIN_MONTE_CARLO_ROWS // int(dimension))),
                        MAX_MONTE_CARLO_SAMPLES)
        row = monte_carlo_case(f"{label}_{case_label}", side, dimension, int(rank), float(nu),
                               samples=int(effective), device=device)
        row["configuration"] = label
        row["requested_samples"] = int(samples)
        rows.append(row)
    # Independent linearity probes on both sides.
    linearity = max(
        linearity_error(side="left", seed=noise_seed(f"b5-lin-left|{label}")),
        linearity_error(side="right", seed=noise_seed(f"b5-lin-right|{label}")),
    )
    # Unit gate: analytic global trace must equal the closed form.
    analytic_global = sum(
        analytic_noise_trace(dimension, int(rank), float(nu), snapshots=1) * count
        for _, _, dimension, count in classes
    )
    total_nonrank = sum(dimension * count for _, _, dimension, count in classes)
    closed_form = expected_noise_trace(float(nu), int(rank), 1, total_nonrank)
    unit_error = abs(analytic_global - closed_form) / closed_form if closed_form else 0.0

    fields = sorted({key for row in rows for key in row})
    with (output_dir / f"noise_floor_{label}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "configuration": label,
        "device": device,
        "requested_samples_per_case": int(samples),
        "effective_samples_per_case": {row["label"]: row["samples"] for row in rows},
        "rank": int(rank),
        "coordinate_noise_std_nu": float(nu),
        "coordinate_noise_variance": float(nu) ** 2,
        "nu_formula": "sigma * C / physical_batch (audit finding F1)",
        "object_classes": [list(item) for item in classes],
        "total_nonrank": total_nonrank,
        "analytic_global_noise_trace_per_snapshot": analytic_global,
        "closed_form_global_noise_trace_per_snapshot": closed_form,
        "unit_gate_relative_error": unit_error,
        "unit_gate_pass": bool(unit_error < 1e-12),
        "linearity_error": linearity,
        "linearity_gate_pass": bool(linearity < linearity_gate),
        "maximum_trace_relative_error": max(row["relative_trace_error"] for row in rows),
        "maximum_eigen_curve_relative_error": max(row["eigen_curve_relative_error"] for row in rows),
        "montecarlo_gate_pass": bool(
            max(row["relative_trace_error"] for row in rows) < montecarlo_gate
            and max(row["eigen_curve_relative_error"] for row in rows) < montecarlo_gate
        ),
        "seconds": time.time() - started,
        "rows": rows,
    }
    summary["all_gates_pass"] = bool(
        summary["unit_gate_pass"] and summary["linearity_gate_pass"] and summary["montecarlo_gate_pass"]
    )
    (output_dir / f"noise_floor_{label}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def window_geometry(snapshots_by_object: Sequence[Sequence], alpha: float = 1.0):
    """Per-object corrected small-Gram geometry for one detection window.

    Delegates entirely to the B4.2 implementation so the geometry, normalisation and
    negative-eigenvalue clamping are literally the same code as the previous round.
    """
    results = []
    for items in snapshots_by_object:
        geometry = build_gram_geometry(items)
        results.append(correct_geometry(geometry, float(alpha)))
    return results


def global_top_energy(corrected_list, top_ks=(1, 4, 16)):
    """Global Top-k corrected energy = sum over objects of that object's top-k positive
    eigenvalues.  Same aggregation rule as B4.2 controller._analyse's top1/top4."""
    totals = {k: 0.0 for k in top_ks}
    positive_total = 0.0
    observed_total = 0.0
    noise_total = 0.0
    negative_total = 0.0
    for corrected in corrected_list:
        values = corrected.positive_eigenvalues.double()
        positive_total += float(values.sum())
        observed_total += float(corrected.observed_trace)
        noise_total += float(corrected.noise_trace)
        negative_total += float(corrected.negative_trace)
        for k in top_ks:
            totals[k] += float(values[:k].sum())
    denominator = positive_total + negative_total
    return {
        "observed_trace": observed_total,
        "noise_trace": noise_total,
        "corrected_positive_trace": positive_total,
        "negative_trace": negative_total,
        "negative_ratio": negative_total / denominator if denominator else 0.0,
        "corrected_positive_trace_ratio": positive_total / observed_total if observed_total else 0.0,
        "observed_over_noise": observed_total / noise_total if noise_total else 0.0,
        **{f"top{k}_energy": totals[k] for k in top_ks},
        **{
            f"top{k}_ratio": (totals[k] / positive_total if positive_total else 0.0)
            for k in top_ks
        },
    }


def spectral_flatness(corrected_list) -> float:
    """Geometric/arithmetic mean ratio of the pooled positive corrected spectrum."""
    values = torch.cat([c.positive_eigenvalues.double() for c in corrected_list])
    values = values[values > 0]
    if values.numel() == 0:
        return 0.0
    arithmetic = float(values.mean())
    geometric = float(torch.exp(torch.log(values).mean()))
    return geometric / arithmetic if arithmetic > 0 else 0.0
