"""Frozen configuration for experiment B5 (oracle ceiling + large-batch detectability).

AUDIT FINDING F1 (source_audit_b5.md, section 2 Q2)
--------------------------------------------------
``DPOptimizer.scale_grad`` divides by ``expected_batch_size * accumulated_iterations``.
In this codebase ``expected_batch_size`` is the *physical* batch (len(dataset)/len(loader) = 4)
and ``accumulated_iterations`` is permanently 1, because ProjectedGradSampleModule assigns
``param.grad_sample = gs`` instead of accumulating an Opacus list.  The coordinate noise
standard deviation of the post-noise / pre-Adam optimizer input is therefore

    nu = sigma * C / physical_batch          (NOT sigma * C / logical_batch)

Measured end to end in tests/noop_reference/diag.csv: diagnostic_divisor = 4.0 and
implied nu = 0.0841743 against a predicted sigma*C/4 = 0.0841522 (0.026% error).
The user ruled that this is NOT to be fixed, so that phase O stays comparable with the
Fixed-16 baseline and with B0..B4.2.  Every noise floor, H0 quantile and SNR number in
B5 is parameterised by this ``nu``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

# Frozen structural constants of the RoBERTa-base / SST-2 / 512-42 setup.
PHYSICAL_BATCH = 4
PROJECTED_OBJECTS = 72
TRAIN_EXAMPLES = 1024
PHYSICAL_BATCHES_PER_EPOCH = TRAIN_EXAMPLES // PHYSICAL_BATCH  # 256

# Frozen seeds (document section 5).
DATA_SEED = 42
TRAIN_SEED = 42
PROJECTOR_SEED = 10042
DP_NOISE_SEED = 20042
ORACLE_SEED = 30042

BASELINE_SIGMA = 1.06201171875
CLIP_THRESHOLD = 0.5
FIXED16_DEV_ACCURACY = 0.900391
FIXED16_TEST_ACCURACY = 0.901376
FIXED16_DEV_LOSS = 0.692632

DP_VALID = "DP_VALID"
PRIVACY_INVALID = "PRIVACY_INVALID_DIAGNOSTIC"


def parse_windows(raw):
    """``"1-10,11-20"`` -> ``((1, 10), (11, 20))``."""
    text = str(raw).strip()
    if text in ("", "disabled"):
        return ()
    windows = []
    for chunk in text.split(","):
        low, _, high = chunk.strip().partition("-")
        start, end = int(low), int(high)
        if not 0 < start <= end:
            raise ValueError(f"B5 window {chunk!r} is not a positive increasing range")
        windows.append((start, end))
    for previous, following in zip(windows, windows[1:]):
        if following[0] != previous[1] + 1:
            raise ValueError(f"B5 windows must be contiguous, got {windows}")
    return tuple(windows)


@dataclass(frozen=True)
class B5Config:
    mode: str                      # phaseO | phaseD | smoke_O | smoke_D
    result_dir: Path
    run_id: str
    max_steps: int
    noise_multiplier: float
    clip_threshold: float
    accumulation: int
    rank: int
    direction_source: str          # random | oracle
    refresh_every: int             # 40 or 8 for phase O; 0 = never
    oracle_diagnostic: bool
    snapshot_every: int            # 0 = never; 1 = every logical step
    clean_diagnostic: bool
    windows: Tuple[Tuple[int, int], ...] = ()
    physical_batch: int = PHYSICAL_BATCH
    projector_seed: int = PROJECTOR_SEED
    oracle_seed: int = ORACLE_SEED
    alpha: float = 1.0
    spectrum_length: int = 32
    h0_replicates: int = 2048
    h0_check_replicates: int = 4096
    random_overlap_draws: int = 1000
    top_k_detect: int = 4
    exact_relative_tolerance: float = 1e-12
    reconstruction_gate: float = 1e-6
    linearity_gate: float = 1e-6
    montecarlo_gate: float = 0.03
    full_parameter_signature: bool = False

    # ---- derived -------------------------------------------------------
    @property
    def logical_batch(self) -> int:
        return self.physical_batch * self.accumulation

    @property
    def nu(self) -> float:
        """Coordinate noise std of the post-noise/pre-Adam optimizer input (audit F1)."""
        return self.noise_multiplier * self.clip_threshold / self.physical_batch

    @property
    def nu_squared(self) -> float:
        return self.nu ** 2

    @property
    def accountant_sample_rate(self) -> float:
        return self.logical_batch / float(TRAIN_EXAMPLES)

    @property
    def is_phase_o(self) -> bool:
        return self.mode in {"phaseO", "smoke_O"}

    @property
    def is_phase_d(self) -> bool:
        return self.mode in {"phaseD", "smoke_D"}

    @property
    def is_smoke(self) -> bool:
        return self.mode in {"smoke_O", "smoke_D"}

    @property
    def privacy_label(self) -> str:
        reads_clean = self.oracle_diagnostic or self.clean_diagnostic
        return PRIVACY_INVALID if reads_clean else DP_VALID

    @property
    def output_dir(self) -> Path:
        section = "smoke" if self.is_smoke else ("phaseO" if self.is_phase_o else "phaseD")
        return self.result_dir / section / self.run_id

    def validate(self):
        if self.mode not in {"phaseO", "phaseD", "smoke_O", "smoke_D"}:
            raise ValueError(f"Unsupported B5 mode={self.mode!r}")
        if not self.result_dir.is_absolute() or not str(self.result_dir).startswith("/root/autodl-tmp/"):
            raise ValueError("B5 outputs must live on /root/autodl-tmp")
        if self.direction_source not in {"random", "oracle"}:
            raise ValueError(f"Unsupported B5 direction_source={self.direction_source!r}")
        if self.direction_source == "oracle" and not self.oracle_diagnostic:
            raise ValueError("B5 oracle directions require the oracle_diagnostic switch")
        if self.physical_batch != PHYSICAL_BATCH:
            raise ValueError("B5 freezes the physical batch at 4")
        if PHYSICAL_BATCHES_PER_EPOCH % self.accumulation:
            # The only real hazard when changing accumulation: trainer.py's
            # "last short batch of the epoch" branch would emit a truncated logical step.
            raise ValueError(
                f"B5 requires {PHYSICAL_BATCHES_PER_EPOCH} % accumulation == 0, "
                f"got accumulation={self.accumulation}"
            )
        if self.rank <= 0 or self.rank > 64:
            raise ValueError(f"B5 rank={self.rank} is outside the supported range")
        if self.refresh_every < 0:
            raise ValueError("B5 refresh_every must be >= 0")
        if self.is_phase_o:
            if self.refresh_every <= 0 or self.max_steps % self.refresh_every:
                raise ValueError("B5 phase O needs a refresh cadence dividing max_steps")
            if self.snapshot_every or self.windows:
                raise ValueError("B5 phase O takes no snapshots and defines no windows")
            if self.clean_diagnostic:
                raise ValueError("B5 phase O does not record clean scalar norms")
        if self.is_phase_d:
            if self.refresh_every:
                raise ValueError("B5 phase D freezes the carrier for the whole run")
            if self.snapshot_every != 1:
                raise ValueError("B5 phase D snapshots every logical step")
            if not self.windows:
                raise ValueError("B5 phase D requires explicit windows")
            if self.windows[0][0] != 1 or self.windows[-1][1] != self.max_steps:
                raise ValueError("B5 phase D windows must cover steps 1..max_steps")
            if not self.oracle_diagnostic or not self.clean_diagnostic:
                raise ValueError("B5 phase D needs the clean reference and clean scalars")
            if abs(self.alpha - 1.0) > 1e-12:
                raise ValueError("B5 phase D freezes alpha at 1.0")
        if not self.is_smoke:
            if self.rank != 16:
                raise ValueError("B5 formal runs freeze the executed rank at 16")
            if self.is_phase_o and self.max_steps != 200:
                raise ValueError("B5 formal phase O runs 200 steps")
            if self.is_phase_d and self.max_steps != 20:
                raise ValueError("B5 formal phase D runs 20 steps")

    def summary(self):
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "privacy_label": self.privacy_label,
            "max_steps": self.max_steps,
            "physical_batch": self.physical_batch,
            "accumulation": self.accumulation,
            "logical_batch": self.logical_batch,
            "rank": self.rank,
            "direction_source": self.direction_source,
            "refresh_every": self.refresh_every,
            "oracle_diagnostic": self.oracle_diagnostic,
            "clean_diagnostic": self.clean_diagnostic,
            "snapshot_every": self.snapshot_every,
            "windows": [list(window) for window in self.windows],
            "noise_multiplier": self.noise_multiplier,
            "clip_threshold": self.clip_threshold,
            "coordinate_noise_std_nu": self.nu,
            "coordinate_noise_variance": self.nu_squared,
            "nu_formula": "sigma * C / physical_batch  (audit finding F1)",
            "expected_accountant_sample_rate": self.accountant_sample_rate,
            "alpha": self.alpha,
            "projector_seed": self.projector_seed,
            "oracle_seed": self.oracle_seed,
        }


# ---------------------------------------------------------------------------
# Frozen run table (document sections 3.1, 4.2 and 5).  Do not edit after the
# first formal run starts -- preregistration.
# ---------------------------------------------------------------------------

# key -> (run_id, mode, max_steps, accumulation, rank, direction_source,
#         refresh_every, oracle_diagnostic, snapshot_every, clean_diagnostic,
#         windows, sigma)
FORMAL_RUNS = {
    "R1": ("B5_R1_RANDREF16_D42", "phaseO", 200, 16, 16, "random", 40,
           False, 0, False, "disabled", BASELINE_SIGMA),
    "O1": ("B5_O1_ORACLE_STAGE16_D42", "phaseO", 200, 16, 16, "oracle", 40,
           True, 0, False, "disabled", BASELINE_SIGMA),
    "O2": ("B5_O2_ORACLE_FAST16_D42", "phaseO", 200, 16, 16, "oracle", 8,
           True, 0, False, "disabled", BASELINE_SIGMA),
    "B64_SFIX": ("B5_D_B64_SFIX", "phaseD", 20, 16, 16, "random", 0,
                 True, 1, True, "1-10,11-20", BASELINE_SIGMA),
    "B256_SFIX": ("B5_D_B256_SFIX", "phaseD", 20, 64, 16, "random", 0,
                  True, 1, True, "1-10,11-20", BASELINE_SIGMA),
    "B256_SEPS": ("B5_D_B256_SEPS", "phaseD", 20, 64, 16, "random", 0,
                  True, 1, True, "1-10,11-20", 1.2890625),
    "B1024_SFIX": ("B5_D_B1024_SFIX", "phaseD", 20, 256, 16, "random", 0,
                   True, 1, True, "1-10,11-20", BASELINE_SIGMA),
    "B1024_SEPS": ("B5_D_B1024_SEPS", "phaseD", 20, 256, 16, "random", 0,
                   True, 1, True, "1-10,11-20", 3.642578125),
}

PHASE_O_ORDER = ("R1", "O1", "O2")
PHASE_D_ORDER = ("B64_SFIX", "B256_SFIX", "B256_SEPS", "B1024_SFIX", "B1024_SEPS")
FORMAL_ORDER = PHASE_O_ORDER + PHASE_D_ORDER

# epsilon-matched arms, recomputed by sigma_calibration.py and asserted in tests.
EPS_MATCHED_SIGMA = {256: 1.2890625, 1024: 3.642578125}
TARGET_EPSILON = 6.0
TARGET_DELTA = 1e-5


def formal_config(key: str, result_dir: Path) -> B5Config:
    if key not in FORMAL_RUNS:
        raise KeyError(f"Unknown B5 run {key!r}")
    (run_id, mode, steps, accumulation, rank, source, refresh, oracle,
     snapshot, clean, windows, sigma) = FORMAL_RUNS[key]
    config = B5Config(
        mode=mode, result_dir=Path(result_dir), run_id=run_id, max_steps=steps,
        noise_multiplier=sigma, clip_threshold=CLIP_THRESHOLD, accumulation=accumulation,
        rank=rank, direction_source=source, refresh_every=refresh,
        oracle_diagnostic=oracle, snapshot_every=snapshot, clean_diagnostic=clean,
        windows=parse_windows(windows),
    )
    config.validate()
    return config
