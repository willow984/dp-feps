"""Experiment B5: oracle direction ceiling and large-batch signal detectability."""

from .config import B5Config, formal_config, parse_windows
from .common import BufferedBatchIterator, TrainContext


def build_controller(config: B5Config, model, optimizer, manifest):
    """Factory used by the trainer: phase O and phase D share the hook surface."""
    if config.is_phase_o:
        from .refresh_controller import OracleRefreshController
        return OracleRefreshController(config, model, optimizer, manifest)
    if config.is_phase_d:
        from .detect_runner import DetectionController
        return DetectionController(config, model, optimizer, manifest)
    raise ValueError(f"Unsupported B5 mode {config.mode!r}")


__all__ = [
    "B5Config", "BufferedBatchIterator", "TrainContext",
    "build_controller", "formal_config", "parse_windows",
]
