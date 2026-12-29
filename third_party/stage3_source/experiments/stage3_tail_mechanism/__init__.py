"""Stage-3 experiment 3: exact-tail mechanism decomposition."""

from .carrier import (
    TAIL_MECHANISM_MODES,
    apply_tail_mechanism_mode,
    finalize_tail_mechanism_records,
    is_tail_mechanism_mode,
    projected_entries_for_tail_mode,
    summarize_tail_mechanism_records,
    validate_tail_mechanism_contract,
    write_tail_role_manifest,
)
from .keyed_noise import keyed_gaussian, noise_key_digest

__all__ = [
    "TAIL_MECHANISM_MODES",
    "apply_tail_mechanism_mode",
    "finalize_tail_mechanism_records",
    "is_tail_mechanism_mode",
    "projected_entries_for_tail_mode",
    "summarize_tail_mechanism_records",
    "validate_tail_mechanism_contract",
    "write_tail_role_manifest",
    "keyed_gaussian",
    "noise_key_digest",
]
