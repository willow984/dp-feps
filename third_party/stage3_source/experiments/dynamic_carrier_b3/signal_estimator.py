from dataclasses import dataclass
from typing import Dict, Iterable, List


@dataclass(frozen=True)
class DirectionSignal:
    direction_id: int
    raw_signal: float
    clipped_signal: float
    noise_cost: float
    pair_mean_energy: float


class PrivateStageHistory:
    """Stores only scalar functions of optimizer-received post-noise gradients."""

    def __init__(self, direction_ids: Iterable[int], coordinates_per_direction: int):
        self.direction_ids = [int(value) for value in direction_ids]
        self.coordinates_per_direction = int(coordinates_per_direction)
        self._pair_energies: List[List[float]] = []
        self.steps = 0

    def add_step(self, stats: Dict[str, object]) -> None:
        current = [float(value) for value in stats["direction_norm_sq"]]
        if len(current) != len(self.direction_ids):
            raise RuntimeError("Post-noise direction statistics have the wrong rank")
        self.steps += 1
        if self.steps % 2:
            return
        if not bool(stats["has_previous"]):
            raise RuntimeError("Even history step is missing its adjacent predecessor")
        previous = [float(value) for value in stats["previous_norm_sq"]]
        dot = [float(value) for value in stats["adjacent_dot"]]
        if not (len(previous) == len(dot) == len(current)):
            raise RuntimeError("Adjacent-pair statistic lengths disagree")
        self._pair_energies.append(
            [0.25 * (left + right + 2.0 * cross) for left, right, cross in zip(previous, current, dot)]
        )

    def scores(self, tau_squared: float) -> List[DirectionSignal]:
        if self.steps == 0 or self.steps % 2 or len(self._pair_energies) != self.steps // 2:
            raise RuntimeError("Stage history is incomplete")
        pair_count = len(self._pair_energies)
        correction = self.coordinates_per_direction * float(tau_squared) / 2.0
        noise_cost = self.coordinates_per_direction * float(tau_squared)
        results = []
        for index, direction_id in enumerate(self.direction_ids):
            mean_energy = sum(row[index] for row in self._pair_energies) / pair_count
            raw = mean_energy - correction
            results.append(
                DirectionSignal(
                    direction_id=direction_id,
                    raw_signal=raw,
                    clipped_signal=max(raw, 0.0),
                    noise_cost=noise_cost,
                    pair_mean_energy=mean_energy,
                )
            )
        return results
