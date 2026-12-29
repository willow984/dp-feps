from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

from .factors import CompressedUpdate


@dataclass
class RecoveredBasis:
    basis: torch.Tensor
    eigenvalues: torch.Tensor
    small_gram: torch.Tensor
    orthogonality_error: float


def recover_one_sided_history(updates: Sequence[CompressedUpdate]) -> RecoveredBasis:
    if not updates:
        raise RuntimeError("B4 direction recovery received no history factors")
    sides = {item.side for item in updates}
    if len(sides) != 1 or next(iter(sides)) not in {"left", "right"}:
        raise RuntimeError(f"B4 history mixes projection sides: {sorted(sides)}")
    joined = torch.cat([item.history_factor().double() for item in updates], dim=1)
    gram = joined.t() @ joined
    gram = (gram + gram.t()) * 0.5
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    tolerance = max(float(eigenvalues[0].item()) if eigenvalues.numel() else 0.0, 1.0) * 1e-12
    positive = eigenvalues > tolerance
    values = eigenvalues[positive]
    if not values.numel() or not torch.isfinite(values).all():
        raise RuntimeError("B4 recovered spectrum has no finite positive energy")
    basis = joined @ eigenvectors[:, positive]
    basis = basis / torch.sqrt(values).unsqueeze(0)
    basis, _ = torch.linalg.qr(basis, mode="reduced")
    identity = torch.eye(basis.shape[1], dtype=basis.dtype)
    orth_error = float(torch.max(torch.abs(basis.t() @ basis - identity)).item())
    return RecoveredBasis(
        basis=basis.contiguous(),
        eigenvalues=values.contiguous(),
        small_gram=gram.contiguous(),
        orthogonality_error=orth_error,
    )


def coverage_by_rank(spectra: Iterable[torch.Tensor]) -> Dict[int, float]:
    values = [torch.clamp(item.detach().double().cpu(), min=0.0) for item in spectra]
    if not values:
        raise RuntimeError("B4 has no spectra for global rank selection")
    denominator = sum(float(item.sum().item()) for item in values)
    if not torch.isfinite(torch.tensor(denominator)) or denominator <= 0.0:
        raise RuntimeError("B4 global spectrum energy is zero or non-finite")
    available = min(int(item.numel()) for item in values)
    return {
        rank: sum(float(item[:rank].sum().item()) for item in values) / denominator
        for rank in range(1, available + 1)
    }


def choose_shared_rank(
    spectra: Sequence[torch.Tensor], *, threshold: float, minimum: int, granularity: int
) -> Dict[str, object]:
    coverage = coverage_by_rank(spectra)
    available = max(coverage)
    candidates = list(range(minimum, available + 1, granularity))
    if not candidates:
        candidates = [available]
    selected_at_threshold = next(
        (rank for rank in candidates if coverage[rank] >= threshold), None
    )
    # Return a bounded diagnostic rank even when the threshold cannot be met.
    # The controller treats a missing k98 as a gate failure and safely stops.
    selected = selected_at_threshold if selected_at_threshold is not None else candidates[-1]
    diagnostics = {}
    for label, target in (("k95", 0.95), ("k98", 0.98), ("k99", 0.99)):
        diagnostics[label] = next(
            (rank for rank in candidates if coverage[rank] >= target), None
        )
    top = sum(float(item[0].item()) for item in spectra)
    bottom = sum(float(item[available - 1].item()) for item in spectra)
    flatness = top / (bottom + 1e-12)
    return {
        "selected_rank": selected,
        "selected_at_threshold": selected_at_threshold,
        "r_available": available,
        "coverage": coverage,
        "coverage_at_selected": coverage[selected],
        "flatness_ratio": flatness,
        **diagnostics,
    }


def public_orthonormal_basis(dimension: int, rank: int, seed: int) -> torch.Tensor:
    if not 0 < rank <= dimension:
        raise ValueError(f"Invalid public basis shape dimension={dimension}, rank={rank}")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    values = torch.randn(dimension, rank, generator=generator, dtype=torch.float64)
    basis, _ = torch.linalg.qr(values, mode="reduced")
    return basis[:, :rank].contiguous()


def orthogonal_public_residual(
    main_basis: torch.Tensor, residual_rank: int, seed: int
) -> Tuple[torch.Tensor, float]:
    main = main_basis.detach().double().cpu()
    dimension = main.shape[0]
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    candidate = torch.randn(
        dimension,
        residual_rank + max(main.shape[1], 4),
        generator=generator,
        dtype=torch.float64,
    )
    candidate -= main @ (main.t() @ candidate)
    residual, _ = torch.linalg.qr(candidate, mode="reduced")
    residual = residual[:, :residual_rank]
    cross_error = (
        float(torch.max(torch.abs(main.t() @ residual)).item())
        if main.numel() and residual.numel()
        else 0.0
    )
    if residual.shape[1] != residual_rank:
        raise RuntimeError("B4 residual QR did not produce the requested rank")
    return residual.contiguous(), cross_error
