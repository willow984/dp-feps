from dataclasses import dataclass
from typing import Dict, Tuple

import torch


@dataclass
class CompressedUpdate:
    object_index: int
    step: int
    side: str
    parameter_shape: Tuple[int, int]
    left_vectors: torch.Tensor
    singular_values: torch.Tensor
    right_vectors: torch.Tensor
    original_rank: int
    retained_rank: int
    relative_frobenius_error: float

    def dense(self) -> torch.Tensor:
        return (self.left_vectors * self.singular_values.unsqueeze(0)) @ self.right_vectors.t()

    def history_factor(self) -> torch.Tensor:
        vectors = self.right_vectors if self.side == "right" else self.left_vectors
        return vectors * self.singular_values.unsqueeze(0)

    def cpu_payload(self) -> Dict[str, object]:
        return {
            "object_index": self.object_index,
            "step": self.step,
            "side": self.side,
            "parameter_shape": self.parameter_shape,
            "left_vectors": self.left_vectors.cpu(),
            "singular_values": self.singular_values.cpu(),
            "right_vectors": self.right_vectors.cpu(),
            "original_rank": self.original_rank,
            "retained_rank": self.retained_rank,
            "relative_frobenius_error": self.relative_frobenius_error,
        }


def compress_raw_factor(
    raw: Dict[str, object], *, energy_threshold: float, rank_cap: int
) -> CompressedUpdate:
    left = raw["left_factor"].detach().double().cpu()
    right = raw["right_factor"].detach().double().cpu()
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise RuntimeError(
            f"Invalid B4 raw factors: left={tuple(left.shape)}, right={tuple(right.shape)}"
        )
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise RuntimeError("B4 raw applied-update factor is non-finite")
    q_left, r_left = torch.linalg.qr(left, mode="reduced")
    q_right, r_right = torch.linalg.qr(right, mode="reduced")
    core = r_left @ r_right.t()
    u_small, singular, vh_small = torch.linalg.svd(core, full_matrices=False)
    energy = singular.square()
    total = float(energy.sum().item())
    if not total > 0.0:
        raise RuntimeError("B4 applied Adam update has zero singular energy")
    cumulative = torch.cumsum(energy, dim=0) / total
    needed = int(torch.searchsorted(cumulative, torch.tensor(energy_threshold, dtype=cumulative.dtype)).item()) + 1
    kept = min(int(rank_cap), needed, singular.numel())
    retained_energy = float(energy[:kept].sum().item())
    relative_error = max(0.0, 1.0 - retained_energy / total) ** 0.5
    left_vectors = (q_left @ u_small[:, :kept]).contiguous()
    right_vectors = (q_right @ vh_small[:kept, :].t()).contiguous()
    return CompressedUpdate(
        object_index=int(raw["object_index"]),
        step=int(raw["optimizer_step"]),
        side=str(raw["side"]),
        parameter_shape=tuple(int(value) for value in raw["parameter_shape"]),
        left_vectors=left_vectors,
        singular_values=singular[:kept].contiguous(),
        right_vectors=right_vectors,
        original_rank=int(left.shape[1]),
        retained_rank=kept,
        relative_frobenius_error=relative_error,
    )
