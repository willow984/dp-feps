import math
import time
from typing import Dict, List, Sequence

import torch

from experiments.private_adam_basis_b4.factors import CompressedUpdate
from experiments.private_adam_basis_b4.recovery import RecoveredBasis, choose_shared_rank, recover_one_sided_history

from .exact_factors import factor_bytes, truncate_exact


MODES = ("fixed8", "adaptive95", "adaptive98", "adaptive99", "exact")


def recover_in_reference(
    updates: Sequence[CompressedUpdate], reference_basis: torch.Tensor
) -> RecoveredBasis:
    """Exact stage PCA in the current carrier coordinates (never N x N)."""
    reference = reference_basis.detach().double().cpu()
    pieces = [item.history_factor().double() for item in updates]
    coordinates = torch.cat([reference.t() @ piece for piece in pieces], dim=1)
    covariance = coordinates @ coordinates.t()
    covariance = (covariance + covariance.t()) * 0.5
    values, vectors = torch.linalg.eigh(covariance)
    order = torch.argsort(values, descending=True)
    values, vectors = values[order], vectors[:, order]
    tolerance = max(float(values[0]), 1.0) * 1e-12
    positive = values > tolerance
    values, vectors = values[positive], vectors[:, positive]
    if not values.numel() or not torch.isfinite(values).all():
        raise RuntimeError("B4.1 exact recovery has no finite positive spectrum")
    basis = reference @ vectors
    basis, _ = torch.linalg.qr(basis, mode="reduced")
    error = float(torch.max(torch.abs(basis.t() @ basis - torch.eye(basis.shape[1], dtype=basis.dtype))))
    return RecoveredBasis(basis, values, covariance, error)


def all_rank_diagnostics(spectra: Sequence[torch.Tensor], granularity=4, minimum=4):
    base = choose_shared_rank(spectra, threshold=0.90, minimum=minimum, granularity=granularity)
    return {
        **base,
        "k90": base["selected_at_threshold"],
    }


def selected_for_threshold(diagnostics: Dict[str, object], threshold: float):
    key = {0.90: "k90", 0.95: "k95", 0.98: "k98", 0.99: "k99"}.get(round(float(threshold), 2))
    if key is None:
        coverage = diagnostics["coverage"]
        candidates = [rank for rank in coverage if rank >= 4 and rank % 4 == 0]
        return next((rank for rank in candidates if coverage[rank] >= threshold), None)
    return diagnostics[key]


def principal_angle_degrees(a: torch.Tensor, b: torch.Tensor) -> float:
    rank = min(a.shape[1], b.shape[1])
    if rank == 0:
        return 0.0
    qa, _ = torch.linalg.qr(a[:, :rank].double(), mode="reduced")
    qb, _ = torch.linalg.qr(b[:, :rank].double(), mode="reduced")
    singular = torch.linalg.svdvals(qa.t() @ qb).clamp(0, 1)
    singular = torch.where(singular > 1.0 - 1e-12, torch.ones_like(singular), singular)
    return float(torch.rad2deg(torch.acos(singular.min())).item())


def replay_stage(
    histories: Sequence[Sequence[CompressedUpdate]],
    *,
    reference_bases=None,
    granularity=4,
    minimum=4,
) -> List[Dict[str, object]]:
    exact_recovered = [
        recover_in_reference(items, basis) if reference_bases is not None else recover_one_sided_history(items)
        for items, basis in zip(histories, reference_bases or [None] * len(histories))
    ]
    exact_spectra = [item.eigenvalues for item in exact_recovered]
    exact_decision = all_rank_diagnostics(exact_spectra, granularity, minimum)
    rows = []
    for mode in MODES:
        started = time.time()
        replay_histories = [[truncate_exact(item, mode) for item in history] for history in histories]
        recovered = [
            recover_in_reference(items, basis) if reference_bases is not None else recover_one_sided_history(items)
            for items, basis in zip(replay_histories, reference_bases or [None] * len(histories))
        ]
        decision = all_rank_diagnostics([item.eigenvalues for item in recovered], granularity, minimum)
        ranks = [item.retained_rank for history in replay_histories for item in history]
        errors = [item.relative_frobenius_error for history in replay_histories for item in history]
        spectrum_errors = []
        angles = []
        for current, exact in zip(recovered, exact_recovered):
            length = min(current.eigenvalues.numel(), exact.eigenvalues.numel())
            spectrum_errors.append(float(torch.linalg.norm(current.eigenvalues[:length] - exact.eigenvalues[:length]) / (torch.linalg.norm(exact.eigenvalues[:length]) + 1e-12)))
            angles.append(principal_angle_degrees(current.basis, exact.basis))
        rows.append({
            "mode": mode,
            "mean_saved_rank": sum(ranks) / len(ranks),
            "max_saved_rank": max(ranks),
            "mean_error": sum(errors) / len(errors),
            "max_error": max(errors),
            "factor_bytes": sum(factor_bytes(item) for history in replay_histories for item in history),
            "gram_dimension_max": max(item.small_gram.shape[0] for item in recovered),
            "compute_seconds": time.time() - started,
            "mean_spectrum_relative_error": sum(spectrum_errors) / len(spectrum_errors),
            "max_principal_angle_degrees": max(angles),
            "k90": decision["k90"], "k95": decision["k95"],
            "k98": decision["k98"], "k99": decision["k99"],
            "formal_rank_match": {
                key: decision[key] == exact_decision[key] for key in ("k90", "k95", "k98", "k99")
            },
        })
    return rows
