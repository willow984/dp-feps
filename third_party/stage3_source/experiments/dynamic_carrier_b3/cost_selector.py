from dataclasses import dataclass
from typing import Dict, Iterable, List

from .signal_estimator import DirectionSignal


@dataclass(frozen=True)
class SelectionDecision:
    selected_ids: List[int]
    selected_rank: int
    objective_by_rank: Dict[int, float]
    signal_rank_98: int
    signal_rank_99: int


def _diagnostic_signal_rank(ordered: List[DirectionSignal], fraction: float, granularity: int) -> int:
    total = sum(item.clipped_signal for item in ordered)
    if total <= 0.0:
        return granularity
    running = 0.0
    for count, item in enumerate(ordered, start=1):
        running += item.clipped_signal
        if running >= fraction * total:
            return min(len(ordered), ((count + granularity - 1) // granularity) * granularity)
    return len(ordered)


def select_directions(
    scores: Iterable[DirectionSignal],
    *,
    old_active_rank: int,
    engineering_cap: int,
    min_rank: int = 8,
    granularity: int = 8,
    selector_lambda: float = 1.0,
) -> SelectionDecision:
    ordered = sorted(scores, key=lambda item: (-item.clipped_signal, item.direction_id))
    if not ordered:
        raise ValueError("Selector received no candidate directions")
    lower = max(min_rank, old_active_rank // 2)
    upper = min(2 * old_active_rank, engineering_cap, len(ordered))
    lower = ((lower + granularity - 1) // granularity) * granularity
    upper = (upper // granularity) * granularity
    if lower > upper:
        raise RuntimeError(f"No feasible aligned rank in [{lower}, {upper}]")
    objectives: Dict[int, float] = {}
    for rank in range(lower, upper + 1, granularity):
        discarded = sum(item.clipped_signal for item in ordered[rank:])
        retained_noise = sum(item.noise_cost for item in ordered[:rank])
        objectives[rank] = discarded + selector_lambda * retained_noise
    best_rank = min(objectives, key=lambda rank: (objectives[rank], rank))
    return SelectionDecision(
        selected_ids=[item.direction_id for item in ordered[:best_rank]],
        selected_rank=best_rank,
        objective_by_rank=objectives,
        signal_rank_98=_diagnostic_signal_rank(ordered, 0.98, granularity),
        signal_rank_99=_diagnostic_signal_rank(ordered, 0.99, granularity),
    )
