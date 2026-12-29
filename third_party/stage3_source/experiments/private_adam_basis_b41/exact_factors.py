from dataclasses import dataclass
from typing import Dict

import torch

from experiments.private_adam_basis_b4.factors import CompressedUpdate


def exact_factorize(raw: Dict[str, object], relative_tolerance: float = 1e-12) -> CompressedUpdate:
    """Canonicalize L R^T without an energy/rank cap."""
    left = raw["left_factor"].detach().double().cpu()
    right = raw["right_factor"].detach().double().cpu()
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise RuntimeError("Invalid exact B4.1 factor shapes")
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise RuntimeError("Non-finite exact B4.1 factor")
    ql, rl = torch.linalg.qr(left, mode="reduced")
    qr, rr = torch.linalg.qr(right, mode="reduced")
    u, singular, vh = torch.linalg.svd(rl @ rr.t(), full_matrices=False)
    if singular.numel() == 0 or float(singular[0]) <= 0:
        raise RuntimeError("Zero exact B4.1 update")
    keep = int(torch.sum(singular / singular[0] > relative_tolerance).item())
    if keep <= 0:
        raise RuntimeError("Exact B4.1 numerical-rank filter removed every direction")
    return CompressedUpdate(
        object_index=int(raw["object_index"]),
        step=int(raw["optimizer_step"]),
        side=str(raw["side"]),
        parameter_shape=tuple(int(v) for v in raw["parameter_shape"]),
        left_vectors=(ql @ u[:, :keep]).float().contiguous(),
        singular_values=singular[:keep].float().contiguous(),
        right_vectors=(qr @ vh[:keep].t()).float().contiguous(),
        original_rank=int(left.shape[1]),
        retained_rank=keep,
        relative_frobenius_error=0.0,
    )


def exact_reconstruction_error(raw: Dict[str, object], item: CompressedUpdate) -> float:
    """Materialize one test delta on CPU, never used by training."""
    expected = raw["left_factor"].detach().float().cpu() @ raw["right_factor"].detach().float().cpu().t()
    actual = item.dense().float()
    return float(torch.linalg.norm(actual - expected) / (torch.linalg.norm(expected) + 1e-12))


def truncate_exact(item: CompressedUpdate, mode: str) -> CompressedUpdate:
    if mode == "exact":
        keep = item.retained_rank
    elif mode == "fixed8":
        keep = min(8, item.retained_rank)
    else:
        targets = {"adaptive95": 0.95, "adaptive98": 0.98, "adaptive99": 0.99}
        if mode not in targets:
            raise ValueError(f"Unknown replay mode={mode}")
        energy = item.singular_values.double().square()
        cumulative = torch.cumsum(energy, 0) / energy.sum()
        keep = int(torch.searchsorted(cumulative, torch.tensor(targets[mode], dtype=cumulative.dtype)).item()) + 1
    energy = item.singular_values.double().square()
    retained = float(energy[:keep].sum() / energy.sum())
    return CompressedUpdate(
        object_index=item.object_index,
        step=item.step,
        side=item.side,
        parameter_shape=item.parameter_shape,
        left_vectors=item.left_vectors[:, :keep].contiguous(),
        singular_values=item.singular_values[:keep].contiguous(),
        right_vectors=item.right_vectors[:, :keep].contiguous(),
        original_rank=item.original_rank,
        retained_rank=keep,
        relative_frobenius_error=max(0.0, 1.0 - retained) ** 0.5,
    )


def factor_bytes(item: CompressedUpdate) -> int:
    return sum(t.numel() * t.element_size() for t in (item.left_vectors, item.singular_values, item.right_vectors))
