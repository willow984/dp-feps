from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class B42Config:
    mode: str
    result_dir: Path
    max_steps: int
    noise_multiplier: float
    clip_threshold: float
    logical_batch_size: int
    projector_seed: int
    branch_id: str = "common"
    method: str = "m1"
    alpha: float = 0.0
    common_selection_path: str = ""
    stage_length: int = 40
    probe_rank: int = 8
    probe_blocks: int = 5
    probe_block_steps: int = 8
    snapshot_interval: int = 4
    threshold: float = 0.95
    residual_rank: int = 4
    granularity: int = 4
    minimum_rank: int = 4
    executed_rank_cap: int = 64
    exact_relative_tolerance: float = 1e-12
    reconstruction_gate: float = 1e-6
    reliable_trace_fraction: float = 0.03

    def validate(self):
        if self.mode not in {"common", "branch", "smoke_common", "smoke_branch"}:
            raise ValueError(f"Unsupported B4.2 mode={self.mode}")
        if not self.result_dir.is_absolute() or not str(self.result_dir).startswith("/root/autodl-tmp/"):
            raise ValueError("B4.2 outputs must be on /root/autodl-tmp")
        if self.method not in {"m1", "m12"}:
            raise ValueError("B4.2 method must be m1 or m12")
        if round(float(self.alpha), 2) not in {0.0, 0.75, 1.0, 1.25}:
            raise ValueError("B4.2 alpha is outside the preregistered set")
        if self.method == "m12" and self.alpha == 0:
            raise ValueError("B4.2 has no alpha-zero temporal branch")
        if self.logical_batch_size != 64 or self.threshold != 0.95 or self.residual_rank != 4:
            raise ValueError("B4.2 frozen batch/threshold/residual configuration changed")
        if self.stage_length % self.snapshot_interval or self.snapshots_per_stage != 10:
            if not self.is_smoke:
                raise ValueError("B4.2 formal stages require ten equally spaced snapshots")
        if self.probe_blocks * self.probe_block_steps != self.stage_length:
            raise ValueError("B4.2 probe blocks must exactly cover the common prefix")
        if not self.is_common and not self.common_selection_path:
            raise ValueError("B4.2 branch requires common selections")

    @property
    def is_common(self):
        return self.mode in {"common", "smoke_common"}

    @property
    def is_smoke(self):
        return self.mode in {"smoke_common", "smoke_branch"}

    @property
    def snapshots_per_stage(self):
        return self.stage_length // self.snapshot_interval

    @property
    def coordinate_noise_std(self):
        return self.noise_multiplier * self.clip_threshold / self.logical_batch_size

    @property
    def tau_squared(self):
        return self.coordinate_noise_std ** 2


FORMAL_CONFIGS = (
    ("A0", "A0_M1_A000", "B42_M1_A000_D42", "m1", 0.00),
    ("A1", "A1_M1_A075", "B42_M1_A075_D42", "m1", 0.75),
    ("A2", "A2_M1_A100", "B42_M1_A100_D42", "m1", 1.00),
    ("A3", "A3_M1_A125", "B42_M1_A125_D42", "m1", 1.25),
    ("B1", "B1_M12_A075", "B42_M12_A075_D42", "m12", 0.75),
    ("B2", "B2_M12_A100", "B42_M12_A100_D42", "m12", 1.00),
    ("B3", "B3_M12_A125", "B42_M12_A125_D42", "m12", 1.25),
)


def config_key(method, alpha):
    return f"{method}_a{int(round(float(alpha) * 100)):03d}"

