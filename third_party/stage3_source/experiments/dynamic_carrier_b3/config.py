from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class B3Config:
    mode: str
    engineering_cap: int
    result_dir: Path
    max_steps: int
    noise_multiplier: float
    clip_threshold: float
    logical_batch_size: int
    stage_length: int = 20
    min_rank: int = 8
    granularity: int = 8
    reference_rank: int = 16
    selector_lambda: float = 1.0
    refresh_step: int = 100

    def validate(self) -> None:
        if self.mode not in {"preflight", "dynamic"}:
            raise ValueError(f"Unsupported B3 mode: {self.mode}")
        if self.engineering_cap < self.min_rank:
            raise ValueError("Engineering cap is below the minimum active rank")
        if self.engineering_cap % self.granularity:
            raise ValueError("Engineering cap must be aligned to the rank granularity")
        if self.mode == "dynamic" and self.engineering_cap < 16:
            raise ValueError("Dynamic B3 requires room for rank-8 plus rank-8 exploration")
        if self.stage_length <= 0 or self.stage_length % 2:
            raise ValueError("Stage length must be a positive even number")
        if self.reference_rank != 16:
            raise ValueError("B3 is frozen to fixed-reference rank 16")
        if self.logical_batch_size != 64:
            raise ValueError("B3 is frozen to logical batch size 64")
        if not self.result_dir.is_absolute():
            raise ValueError("B3 result directory must be absolute")
        if not str(self.result_dir).startswith("/root/autodl-tmp/"):
            raise ValueError("B3 outputs must remain on the data disk")

    @property
    def tau_squared(self) -> float:
        return (
            self.noise_multiplier * self.clip_threshold / self.logical_batch_size
        ) ** 2
