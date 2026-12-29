from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class B41Config:
    mode: str
    result_dir: Path
    max_steps: int
    noise_multiplier: float
    clip_threshold: float
    logical_batch_size: int
    projector_seed: int
    threshold: float = 0.98
    residual_rank: int = 8
    branch_id: str = "common"
    common_direction_path: str = ""
    stage_length: int = 40
    probe_rank: int = 8
    probe_blocks: int = 5
    probe_block_steps: int = 8
    snapshot_interval: int = 4
    granularity: int = 4
    minimum_rank: int = 4
    executed_rank_cap: int = 64
    exact_relative_tolerance: float = 1e-12
    reconstruction_gate: float = 1e-6
    orthogonality_gate: float = 1e-5

    def validate(self):
        if self.mode not in {"common", "branch", "smoke_common", "smoke_branch"}:
            raise ValueError(f"Unsupported B4.1 mode={self.mode}")
        if not self.result_dir.is_absolute() or not str(self.result_dir).startswith("/root/autodl-tmp/"):
            raise ValueError("B4.1 outputs must be on /root/autodl-tmp")
        if self.logical_batch_size != 64:
            raise ValueError("B4.1 logical batch size is frozen to 64")
        if self.stage_length % self.snapshot_interval:
            raise ValueError("B4.1 snapshot interval must divide stage length")
        if self.probe_blocks * self.probe_block_steps != self.stage_length:
            raise ValueError("B4.1 probe blocks must cover the common stage")
        if self.mode in {"branch", "smoke_branch"} and not self.common_direction_path:
            raise ValueError("B4.1 branch requires common directions")
        if not 0 < self.threshold <= 1 or self.residual_rank not in {4, 8}:
            raise ValueError("Invalid B4.1 threshold or residual rank")

    @property
    def is_common(self):
        return self.mode in {"common", "smoke_common"}

    @property
    def snapshots_per_stage(self):
        return self.stage_length // self.snapshot_interval

    @property
    def tau_squared(self):
        return (self.noise_multiplier * self.clip_threshold / self.logical_batch_size) ** 2
