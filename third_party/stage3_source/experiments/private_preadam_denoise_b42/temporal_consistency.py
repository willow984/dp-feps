from __future__ import annotations

from dataclasses import dataclass

import torch

from .analytic_noise_floor import CorrectedGeometry, GramGeometry, correct_geometry, matrices_in_basis


@dataclass
class TemporalResult:
    physical_basis: torch.Tensor
    scores: torch.Tensor
    early_energy: torch.Tensor
    late_energy: torch.Tensor
    early_trace: float
    late_trace: float
    early_late_overlap: float
    single_window_ratio: float
    corrected_before: CorrectedGeometry


def harmonic_scores(early, late, epsilon=1e-12):
    early = torch.clamp(early, min=0.0)
    late = torch.clamp(late, min=0.0)
    return 2 * early * late / (early + late + float(epsilon))


def subspace_overlap(a, b, rank=4):
    k = min(int(rank), a.shape[1], b.shape[1])
    if k <= 0:
        return 0.0
    qa, _ = torch.linalg.qr(a[:, :k].double(), mode="reduced")
    qb, _ = torch.linalg.qr(b[:, :k].double(), mode="reduced")
    return float(torch.sum((qa.t() @ qb) ** 2) / k)


def temporal_consistency(snapshots, alpha):
    if len(snapshots) % 2:
        raise ValueError("B4.2 temporal history must split into equal consecutive windows")
    half = len(snapshots) // 2
    if half <= 0:
        raise ValueError("B4.2 temporal windows are empty")
    from .analytic_noise_floor import build_gram_geometry
    combined = build_gram_geometry(snapshots)
    corrected = correct_geometry(combined, alpha)
    early_obs, early_noise = matrices_in_basis(snapshots[:half], combined.union_basis)
    late_obs, late_noise = matrices_in_basis(snapshots[half:], combined.union_basis)
    early_corr = correct_geometry(GramGeometry(combined.union_basis, early_obs, early_noise), alpha)
    late_corr = correct_geometry(GramGeometry(combined.union_basis, late_obs, late_noise), alpha)
    vectors = corrected.coordinate_vectors
    early_energy = torch.clamp(torch.diagonal(vectors.t() @ early_corr.corrected @ vectors), min=0.0)
    late_energy = torch.clamp(torch.diagonal(vectors.t() @ late_corr.corrected @ vectors), min=0.0)
    scores = harmonic_scores(early_energy, late_energy)
    order = torch.argsort(scores, descending=True)
    tolerance = max(float(torch.max(torch.cat([early_energy, late_energy]))) if early_energy.numel() else 0.0, 1.0) * 1e-12
    single = torch.logical_xor(early_energy > tolerance, late_energy > tolerance)
    return TemporalResult(
        physical_basis=corrected.physical_basis[:, order].contiguous(),
        scores=scores[order].contiguous(),
        early_energy=early_energy[order].contiguous(),
        late_energy=late_energy[order].contiguous(),
        early_trace=early_corr.corrected_positive_trace,
        late_trace=late_corr.corrected_positive_trace,
        early_late_overlap=subspace_overlap(early_corr.physical_basis, late_corr.physical_basis, 4),
        single_window_ratio=float(single.float().mean()) if single.numel() else 0.0,
        corrected_before=corrected,
    )
