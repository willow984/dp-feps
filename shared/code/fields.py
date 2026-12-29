"""Fixed protected field for experiment 12; this module has no model access.

A field neighbour fixes input tokens, attention, mask locations and all metadata,
and replaces the four target labels at PROTECTED_TARGET_INDICES as one package.
The canonical view erases that entire package.  It carries no source ID, text
hash, original-target backup, or any other metadata into the model interface.
"""
from __future__ import annotations

from collections.abc import Mapping

PROTECTED_TARGET_INDICES = (0, 5, 10, 15)
SEQUENCE_LENGTH = 128
ORIGINAL_TARGET_COUNT = 19
CANONICAL_TARGET_COUNT = 15
LOSS_DIVISOR = 19
MASK_TOKEN_ID = 50264
PAD_TOKEN_ID = 1
VOCAB_SIZE = 50265
MODEL_KEYS = ("input_ids", "attention_mask", "masked_positions", "targets")


def _integers(value, name):
    if not isinstance(value, (list, tuple)) or any(type(x) is not int for x in value):
        raise ValueError(f"{name} must be a list/tuple of integers")
    return value


def validate_record(record, *, canonical_view=False):
    """Validate a raw 19-target record, or an explicitly marked 15-target view.

    Empty target lists are intentionally illegal in this experiment's field
    schema.  Generic zero-target loss handling belongs to the training runtime.
    A canonical view must preserve exactly the original 19 input mask locations,
    with target positions obtained by dropping indices 0, 5, 10, 15.
    """
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping")
    if any(key not in record for key in MODEL_KEYS):
        raise ValueError("missing required model field")
    ids = _integers(record["input_ids"], "input_ids")
    attention = _integers(record["attention_mask"], "attention_mask")
    positions = _integers(record["masked_positions"], "masked_positions")
    targets = _integers(record["targets"], "targets")
    if len(ids) != SEQUENCE_LENGTH or len(attention) != SEQUENCE_LENGTH:
        raise ValueError("input_ids and attention_mask must each have length 128")
    expected_count = CANONICAL_TARGET_COUNT if canonical_view else ORIGINAL_TARGET_COUNT
    if len(positions) != expected_count or len(targets) != expected_count:
        raise ValueError(f"expected exactly {expected_count} aligned positions/targets")
    if any(token < 0 or token >= VOCAB_SIZE for token in (*ids, *targets)):
        raise ValueError("token ID outside RoBERTa vocabulary")
    if any(value not in (0, 1) for value in attention):
        raise ValueError("attention_mask must contain only 0/1")
    if any(a >= b for a, b in zip(positions, positions[1:])):
        raise ValueError("masked_positions must remain in strictly increasing order")
    if any(pos < 0 or pos >= SEQUENCE_LENGTH for pos in positions):
        raise ValueError("masked position outside sequence")
    input_masks = [i for i, token in enumerate(ids) if token == MASK_TOKEN_ID]
    if len(input_masks) != ORIGINAL_TARGET_COUNT:
        raise ValueError("input must preserve exactly 19 original mask locations")
    expected_positions = input_masks
    if canonical_view:
        expected_positions = [p for i, p in enumerate(input_masks)
                              if i not in PROTECTED_TARGET_INDICES]
        if set(record) != set(MODEL_KEYS) | {"loss_divisor"}:
            raise ValueError("canonical view may contain only four model fields and loss_divisor")
    if list(positions) != expected_positions:
        raise ValueError("masked_positions must match the fixed original input mask locations")
    if any(attention[pos] != 1 for pos in input_masks):
        raise ValueError("all original masked positions must remain attended")
    if "loss_divisor" in record and (type(record["loss_divisor"]) is not int or
                                     record["loss_divisor"] != LOSS_DIVISOR):
        raise ValueError("loss_divisor must remain exactly 19")
    if canonical_view and "loss_divisor" not in record:
        raise ValueError("canonical view requires loss_divisor=19")
    return True


def pad_record(record):
    """Pad the one inherited 127-token private record without changing disk data.

    Historical split files are copied byte for byte.  The public deterministic
    length adapter runs before raw_view/canonical for every branch and keeps all
    existing tokens, targets, positions, and source metadata unchanged.
    """
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping")
    if any(key not in record for key in MODEL_KEYS):
        raise ValueError("missing required model field")
    result = dict(record)
    for key in MODEL_KEYS:
        result[key] = list(_integers(record[key], key))
    size = len(result["input_ids"])
    if size not in (127, 128) or len(result["attention_mask"]) != size:
        raise ValueError("only historical 127-token or standard 128-token records are accepted")
    if size == 127:
        result["input_ids"].append(PAD_TOKEN_ID)
        result["attention_mask"].append(0)
    validate_record(result)
    return result


def raw_view(record):
    """Return a fresh five-key model view; the fixed denominator is always 19."""
    validate_record(record)
    result = {key: list(record[key]) for key in MODEL_KEYS}
    result["loss_divisor"] = LOSS_DIVISOR
    return result


def canonical(record):
    """Erase the four protected labels while preserving input and denominator."""
    result = raw_view(record)
    keep = [i for i in range(ORIGINAL_TARGET_COUNT) if i not in PROTECTED_TARGET_INDICES]
    result["masked_positions"] = [record["masked_positions"][i] for i in keep]
    result["targets"] = [record["targets"][i] for i in keep]
    validate_record(result, canonical_view=True)
    return result
