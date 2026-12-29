from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from .analytic_noise_floor import analytic_noise_trace, linearity_error, noise_seed


CASES = (
    ("left_8", "left", 3072, 8),
    ("right_8", "right", 768, 8),
    ("left_16", "left", 3072, 16),
    ("right_32", "right", 768, 32),
    ("left_48", "left", 3072, 48),
    ("right_64", "right", 768, 64),
    ("nonprojected", "ordinary", 768, 1),
)


def monte_carlo_case(label, side, dimension, rank, noise_std, samples=2048, device="cpu"):
    started = time.time()
    generator = torch.Generator(device=device).manual_seed(noise_seed(label))
    covariance = torch.zeros(rank, rank, dtype=torch.float64)
    trace_values = []
    batch = 8 if device == "cuda" else 2
    remaining = int(samples)
    while remaining:
        count = min(batch, remaining)
        values = torch.randn(count, dimension, rank, generator=generator, device=device, dtype=torch.float32)
        values.mul_(float(noise_std))
        traces = torch.sum(values.square(), dim=(1, 2)).double().cpu()
        trace_values.append(traces)
        covariance.add_(torch.einsum("bdr,bds->rs", values, values).double().cpu())
        remaining -= count
    traces = torch.cat(trace_values)
    covariance /= samples
    theory_trace = analytic_noise_trace(dimension, rank, noise_std)
    mean_trace = float(traces.mean())
    standard_error = float(traces.std(unbiased=True) / math.sqrt(samples))
    ci_low, ci_high = mean_trace - 1.96 * standard_error, mean_trace + 1.96 * standard_error
    expected_eigenvalue = dimension * float(noise_std) ** 2
    eigenvalues = torch.linalg.eigvalsh(covariance)
    eigen_curve_error = float(
        torch.linalg.norm(eigenvalues - expected_eigenvalue)
        / (torch.linalg.norm(torch.full_like(eigenvalues, expected_eigenvalue)) + 1e-15)
    )
    relative_error = abs(mean_trace - theory_trace) / theory_trace
    linear_error = 0.0 if side == "ordinary" else linearity_error(side=side, rank=min(rank, 8), seed=noise_seed(label + "_linear"))
    return {
        "label": label, "side": side, "nonrank_dimension": dimension, "rank": rank,
        "samples": samples, "noise_std": noise_std, "noise_variance": noise_std ** 2,
        "theory_trace": theory_trace, "monte_carlo_mean": mean_trace,
        "ci95_low": ci_low, "ci95_high": ci_high, "relative_trace_error": relative_error,
        "eigen_curve_relative_error": eigen_curve_error, "linearity_error": linear_error,
        "pass": relative_error < 0.03 and eigen_curve_error < 0.03 and linear_error < 1e-6,
        "seconds": time.time() - started,
    }


def run_validation(output_dir: Path, noise_std: float, samples=2048):
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [monte_carlo_case(*case, noise_std, samples=samples, device=device) for case in CASES]
    fields = list(rows[0])
    with (output_dir / "noise_floor_validation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    summary = {
        "device": device, "samples_per_case": samples, "noise_std": noise_std,
        "noise_variance": noise_std ** 2, "all_pass": all(row["pass"] for row in rows),
        "maximum_trace_relative_error": max(row["relative_trace_error"] for row in rows),
        "maximum_eigen_curve_relative_error": max(row["eigen_curve_relative_error"] for row in rows),
        "maximum_linearity_error": max(row["linearity_error"] for row in rows),
        "normalization": "noise is added to clipped sum with std=sigma*C, then divided once by logical batch 64",
        "rows": rows,
    }
    (output_dir / "noise_floor_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["all_pass"]:
        raise RuntimeError("B4.2 analytic noise-floor validation failed")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--noise-std", type=float, required=True)
    parser.add_argument("--samples", type=int, default=2048)
    args = parser.parse_args()
    print(json.dumps(run_validation(args.output_dir, args.noise_std, args.samples), sort_keys=True))
