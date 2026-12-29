from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch


@dataclass(frozen=True)
class TransportAudit:
    rank_axis: int
    retained_coordinates: int
    new_coordinates: int
    dropped_coordinates: int
    retained_exact: bool
    new_m_zero: Optional[bool]
    new_v_nonnegative: Optional[bool]
    initialization: str


def unique_rank_axis(
    tensor: torch.Tensor,
    rank: int,
    *,
    preferred_axis: Optional[int] = None,
) -> int:
    if preferred_axis is not None:
        axis = int(preferred_axis)
        if axis < 0:
            axis += tensor.dim()
        if not 0 <= axis < tensor.dim():
            raise RuntimeError(
                f"Preferred rank axis {preferred_axis} is outside tensor ndim={tensor.dim()}"
            )
        if int(tensor.shape[axis]) != int(rank):
            raise RuntimeError(
                f"Preferred rank axis {axis} has size={tensor.shape[axis]}, expected rank={rank}, "
                f"shape={tuple(tensor.shape)}"
            )
        return axis
    axes = [axis for axis, size in enumerate(tensor.shape) if size == int(rank)]
    if len(axes) != 1:
        raise RuntimeError(
            f"Cannot uniquely identify rank axis in shape={tuple(tensor.shape)}, rank={rank}, axes={axes}"
        )
    return axes[0]


def transport_tensor(
    tensor: torch.Tensor,
    old_ids: Iterable[int],
    new_ids: Iterable[int],
    *,
    state_key: str,
    force_all_new: bool = False,
    rank_axis: Optional[int] = None,
) -> Tuple[torch.Tensor, TransportAudit]:
    old_ids = [int(value) for value in old_ids]
    new_ids = [int(value) for value in new_ids]
    axis = unique_rank_axis(tensor, len(old_ids), preferred_axis=rank_axis)
    new_shape = list(tensor.shape)
    new_shape[axis] = len(new_ids)
    output = torch.zeros(new_shape, dtype=tensor.dtype, device=tensor.device)
    old_positions: Dict[int, int] = {direction_id: index for index, direction_id in enumerate(old_ids)}
    retained = []
    new_positions = []
    for new_position, direction_id in enumerate(new_ids):
        old_position = None if force_all_new else old_positions.get(direction_id)
        if old_position is None:
            new_positions.append(new_position)
            continue
        output.select(axis, new_position).copy_(tensor.select(axis, old_position))
        retained.append((old_position, new_position))
    initialization = "retained_or_zero"
    if state_key in {"exp_avg_sq", "max_exp_avg_sq"} and new_positions:
        rank_mean = tensor.mean(dim=axis)
        for new_position in new_positions:
            output.select(axis, new_position).copy_(rank_mean)
        initialization = "retained_or_old_rank_axis_mean"
    retained_exact = all(
        torch.equal(output.select(axis, new_position), tensor.select(axis, old_position))
        for old_position, new_position in retained
    )
    if not retained_exact:
        raise RuntimeError("Retained Adam coordinates changed during transport")
    new_m_zero = None
    new_v_nonnegative = None
    if new_positions and state_key == "exp_avg":
        new_m_zero = all(int(torch.count_nonzero(output.select(axis, position)).item()) == 0 for position in new_positions)
        if not new_m_zero:
            raise RuntimeError("New first-moment coordinates are not zero")
    if new_positions and state_key in {"exp_avg_sq", "max_exp_avg_sq"}:
        new_v_nonnegative = all(bool(torch.all(output.select(axis, position) >= 0)) for position in new_positions)
        if not new_v_nonnegative:
            raise RuntimeError("New second-moment coordinates are negative")
    return output, TransportAudit(
        rank_axis=axis,
        retained_coordinates=len(retained),
        new_coordinates=len(new_positions),
        dropped_coordinates=len(old_ids) - len(retained),
        retained_exact=retained_exact,
        new_m_zero=new_m_zero,
        new_v_nonnegative=new_v_nonnegative,
        initialization=initialization,
    )
