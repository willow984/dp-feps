from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Sequence

import torch

from .preadam_snapshot import PreadamSnapshot


@dataclass
class GramGeometry:
    union_basis: torch.Tensor
    observed: torch.Tensor
    noise: torch.Tensor


@dataclass
class CorrectedGeometry:
    union_basis: torch.Tensor
    observed: torch.Tensor
    noise: torch.Tensor
    corrected: torch.Tensor
    raw_eigenvalues: torch.Tensor
    positive_eigenvalues: torch.Tensor
    coordinate_vectors: torch.Tensor
    physical_basis: torch.Tensor
    observed_trace: float
    noise_trace: float
    corrected_positive_trace: float
    negative_trace: float
    negative_ratio: float


def _basis_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def union_basis(snapshots: Sequence[PreadamSnapshot]):
    if not snapshots:
        raise RuntimeError("B4.2 geometry received no snapshots")
    unique = []
    seen = set()
    for item in snapshots:
        basis = item.carrier_basis.detach().double().cpu()
        key = _basis_sha(basis.float())
        if key not in seen:
            unique.append(basis)
            seen.add(key)
    joined = torch.cat(unique, dim=1)
    q, r = torch.linalg.qr(joined, mode="reduced")
    diagonal = torch.abs(torch.diagonal(r))
    tolerance = max(float(diagonal.max()) if diagonal.numel() else 0.0, 1.0) * 1e-10
    rank = int(torch.sum(diagonal > tolerance).item())
    if rank <= 0:
        raise RuntimeError("B4.2 carrier union has zero numerical rank")
    return q[:, :rank].contiguous()


def matrices_in_basis(snapshots: Sequence[PreadamSnapshot], basis: torch.Tensor):
    q = basis.detach().double().cpu()
    observed = torch.zeros(q.shape[1], q.shape[1], dtype=torch.float64)
    noise = torch.zeros_like(observed)
    for item in snapshots:
        history = item.factor.history_factor().detach().double().cpu()
        coordinates = q.t() @ history
        observed.add_(coordinates @ coordinates.t())
        mapped_basis = q.t() @ item.carrier_basis.detach().double().cpu()
        coefficient = item.nonrank_dimension * item.noise_std ** 2 * item.mapping_scale ** 2
        noise.add_(mapped_basis @ mapped_basis.t(), alpha=coefficient)
    return (observed + observed.t()) * 0.5, (noise + noise.t()) * 0.5


def build_gram_geometry(snapshots: Sequence[PreadamSnapshot]):
    basis = union_basis(snapshots)
    observed, noise = matrices_in_basis(snapshots, basis)
    return GramGeometry(basis, observed, noise)


def correct_geometry(geometry: GramGeometry, alpha: float):
    corrected = geometry.observed - float(alpha) * geometry.noise
    corrected = (corrected + corrected.t()) * 0.5
    values, vectors = torch.linalg.eigh(corrected)
    order = torch.argsort(values, descending=True)
    values, vectors = values[order], vectors[:, order]
    positive = torch.clamp(values, min=0.0)
    negative_trace = float(torch.clamp(-values, min=0.0).sum())
    positive_trace = float(positive.sum())
    denominator = positive_trace + negative_trace
    physical = geometry.union_basis @ vectors
    return CorrectedGeometry(
        union_basis=geometry.union_basis,
        observed=geometry.observed,
        noise=geometry.noise,
        corrected=corrected,
        raw_eigenvalues=values,
        positive_eigenvalues=positive,
        coordinate_vectors=vectors,
        physical_basis=physical,
        observed_trace=float(torch.trace(geometry.observed)),
        noise_trace=float(torch.trace(geometry.noise)),
        corrected_positive_trace=positive_trace,
        negative_trace=negative_trace,
        negative_ratio=negative_trace / denominator if denominator else 0.0,
    )


def analytic_noise_trace(nonrank_dimension, rank, noise_std, snapshots=1, mapping_scale=1.0):
    return float(snapshots) * int(nonrank_dimension) * int(rank) * float(noise_std) ** 2 * float(mapping_scale) ** 2


def linearity_error(side="right", rows=13, cols=17, rank=5, seed=1):
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    basis_dim = cols if side == "right" else rows
    q, _ = torch.linalg.qr(torch.randn(basis_dim, rank, generator=generator, dtype=torch.float64))
    a = torch.randn(rows if side == "right" else cols, rank, generator=generator, dtype=torch.float64)
    b = torch.randn(a.shape, generator=generator, dtype=torch.float64)
    scalar = 1.731
    transform = (lambda x: x @ q.t()) if side == "right" else (lambda x: q @ x.t())
    add = torch.linalg.norm(transform(a + b) - transform(a) - transform(b)) / (torch.linalg.norm(transform(a + b)) + 1e-15)
    scale = torch.linalg.norm(transform(scalar * a) - scalar * transform(a)) / (torch.linalg.norm(transform(a)) + 1e-15)
    return max(float(add), float(scale))


def noise_seed(label):
    payload = f"dpgrape-b42-noise-only|{label}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)

