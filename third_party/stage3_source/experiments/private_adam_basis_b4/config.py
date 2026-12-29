from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class B4Config:
    mode: str
    result_dir: Path
    max_steps: int
    noise_multiplier: float
    clip_threshold: float
    logical_batch_size: int
    projector_seed: int
    stage_length: int = 40
    probe_rank: int = 8
    probe_blocks: int = 5
    probe_block_steps: int = 8
    snapshot_interval: int = 4
    factor_cap: int = 8
    factor_energy: float = 0.99
    factor_error_gate: float = 0.05
    residual_rank: int = 8
    main_granularity: int = 4
    main_min_rank: int = 4
    main_energy: float = 0.98
    executed_rank_cap: int = 64
    flatness_gate: float = 2.0
    orthogonality_gate: float = 1e-5

    def validate(self) -> None:
        if self.mode not in {"smoke", "formal"}:
            raise ValueError(f"Unsupported B4 mode: {self.mode}")
        if not self.result_dir.is_absolute() or not str(self.result_dir).startswith("/root/autodl-tmp/"):
            raise ValueError("B4 result directory must be absolute and on /root/autodl-tmp")
        if self.logical_batch_size != 64:
            raise ValueError("B4 is frozen to logical batch size 64")
        if self.stage_length <= 0 or self.max_steps <= 0:
            raise ValueError("B4 stage length and max steps must be positive")
        if self.probe_blocks * self.probe_block_steps != self.stage_length:
            raise ValueError("Probe blocks must exactly cover the first B4 stage")
        if self.stage_length % self.snapshot_interval:
            raise ValueError("Snapshot interval must divide the stage length")
        if self.stage_length // self.snapshot_interval != 10 and self.mode == "formal":
            raise ValueError("Formal B4 requires exactly ten snapshots per stage")
        if not (0.0 < self.factor_energy <= 1.0 and 0.0 < self.main_energy <= 1.0):
            raise ValueError("B4 energy thresholds must lie in (0, 1]")
        if self.main_min_rank % self.main_granularity:
            raise ValueError("Minimum main rank must align with the rank granularity")
        if self.residual_rank + self.main_min_rank > self.executed_rank_cap:
            raise ValueError("B4 minimum executed rank exceeds the engineering cap")
        if self.probe_rank > self.executed_rank_cap or self.factor_cap <= 0:
            raise ValueError("Invalid B4 probe/factor rank")

    @property
    def snapshots_per_stage(self) -> int:
        return self.stage_length // self.snapshot_interval

    @property
    def tau_squared(self) -> float:
        return (self.noise_multiplier * self.clip_threshold / self.logical_batch_size) ** 2
