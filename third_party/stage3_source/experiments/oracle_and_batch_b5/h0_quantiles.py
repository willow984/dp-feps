"""H0 standard part: pure-noise Monte Carlo distribution of the global Top-k
corrected energy (document section 4.3).

Under H0 the optimizer input contains only DP noise.  With a frozen orthonormal
carrier and mapping_scale = 1 the B4.2 small-Gram of one object over a K-snapshot
window reduces exactly to

    G_obs = C^T C,   C = vstack of the K noise coordinate matrices, shape (K*d, rank)
    G_noise = K * d * nu^2 * I_rank

so a replicate is drawn by sampling ``C ~ N(0, nu^2)`` directly.  This is the same
geometry, the same nu, the same K and the same alpha=1 correction the observed
statistic uses, just with the signal removed.  A separate public generator is used
(``noise_seed``), so no training/noise/projector stream is touched.

Cross-check available in the tests: the corrected energies scale exactly as nu^2 while
the Top-k *ratios* are nu-invariant.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from experiments.private_preadam_denoise_b42.analytic_noise_floor import noise_seed


def _grouped(dimensions: Sequence[int]):
    groups: Dict[int, int] = {}
    for value in dimensions:
        groups[int(value)] = groups.get(int(value), 0) + 1
    return sorted(groups.items())


def simulate_topk(*, dimensions: Sequence[int], nu: float, snapshots: int, rank: int,
                  replicates: int, alpha: float = 1.0, seed: int = 0,
                  top_ks=(1, 4, 16), device: str = None,
                  chunk_bytes: int = 1 << 30) -> Dict[str, torch.Tensor]:
    """Return per-replicate global statistics under H0.

    ``dimensions`` is one non-rank dimension per projected object (72 entries).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device).manual_seed(int(seed))
    replicates = int(replicates)
    rank = int(rank)
    totals = {k: torch.zeros(replicates, dtype=torch.float64) for k in top_ks}
    positive_total = torch.zeros(replicates, dtype=torch.float64)
    negative_total = torch.zeros(replicates, dtype=torch.float64)
    observed_total = torch.zeros(replicates, dtype=torch.float64)

    identity = torch.eye(rank, dtype=torch.float32, device=device)
    for dimension, count in _grouped(dimensions):
        rows = int(snapshots) * int(dimension)
        floor = rows * float(nu) ** 2
        draws = replicates * count
        per_draw_bytes = rows * rank * 4
        chunk = max(1, min(draws, chunk_bytes // max(per_draw_bytes, 1)))
        produced = 0
        collected_top = {k: [] for k in top_ks}
        collected_pos, collected_neg, collected_obs = [], [], []
        while produced < draws:
            size = min(chunk, draws - produced)
            sample = torch.randn(size, rows, rank, generator=generator,
                                 device=device, dtype=torch.float32)
            sample.mul_(float(nu))
            gram = sample.transpose(1, 2) @ sample
            del sample
            gram = 0.5 * (gram + gram.transpose(1, 2))
            observed = torch.diagonal(gram, dim1=1, dim2=2).sum(dim=1).double().cpu()
            corrected = gram - float(alpha) * floor * identity
            del gram
            values = torch.linalg.eigvalsh(corrected)
            del corrected
            values = torch.flip(values, dims=(1,)).double()
            positive = torch.clamp(values, min=0.0)
            negative = torch.clamp(-values, min=0.0).sum(dim=1)
            collected_obs.append(observed)
            collected_pos.append(positive.sum(dim=1).cpu())
            collected_neg.append(negative.cpu())
            for k in top_ks:
                collected_top[k].append(positive[:, :k].sum(dim=1).cpu())
            produced += size
        observed_total += torch.cat(collected_obs).reshape(replicates, count).sum(dim=1)
        positive_total += torch.cat(collected_pos).reshape(replicates, count).sum(dim=1)
        negative_total += torch.cat(collected_neg).reshape(replicates, count).sum(dim=1)
        for k in top_ks:
            totals[k] += torch.cat(collected_top[k]).reshape(replicates, count).sum(dim=1)

    result = {f"top{k}_energy": totals[k] for k in top_ks}
    result["corrected_positive_trace"] = positive_total
    result["negative_trace"] = negative_total
    result["observed_trace"] = observed_total
    for k in top_ks:
        result[f"top{k}_ratio"] = torch.where(
            positive_total > 0, totals[k] / positive_total, torch.zeros_like(positive_total)
        )
    return result


def quantiles(sample: torch.Tensor, levels=(0.95, 0.99)) -> Dict[str, float]:
    values = sample.double()
    out = {}
    for level in levels:
        out[f"q{int(round(level * 100))}"] = float(
            torch.quantile(values, torch.tensor(level, dtype=torch.float64))
        )
    out["mean"] = float(values.mean())
    out["std"] = float(values.std(unbiased=True))
    out["max"] = float(values.max())
    return out


def h0_reference(*, dimensions, nu, snapshots, rank, replicates, alpha=1.0,
                 label: str, top_ks=(1, 4, 16), device=None) -> Dict:
    """Full H0 calibration for one (run, window) configuration."""
    started = time.time()
    sample = simulate_topk(
        dimensions=dimensions, nu=nu, snapshots=snapshots, rank=rank,
        replicates=replicates, alpha=alpha, seed=noise_seed(f"b5-h0|{label}"),
        top_ks=top_ks, device=device,
    )
    summary = {
        "label": label,
        "replicates": int(replicates),
        "snapshots_per_window": int(snapshots),
        "rank": int(rank),
        "alpha": float(alpha),
        "coordinate_noise_std_nu": float(nu),
        "generator": f"public independent, seed=noise_seed('b5-h0|{label}')",
        "seconds": time.time() - started,
    }
    for key, values in sample.items():
        for name, value in quantiles(values).items():
            summary[f"{key}_{name}"] = value
    return summary, sample


def exceedance_rate(sample: torch.Tensor, threshold: float) -> float:
    return float((sample.double() > float(threshold)).double().mean())
