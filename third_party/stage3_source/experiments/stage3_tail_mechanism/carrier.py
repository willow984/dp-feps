"""Auditable norm/release/noise/update roles for experiment 3."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Mapping, MutableMapping, Sequence, Tuple

from torch import nn

from experiments.stage3_projection_closure.carrier import (
    EXPECTED_ROBERTA_SST2_CONTRACT,
    LARGE_TAIL_NAMES,
)


TAIL_MECHANISM_MODES = frozenset(
    {
        "tail_freeze",
        "tail_norm_only",
        "tail_noise_only",
        "tail_norm_noise",
        "tail_exact",
        "tail_projected",
    }
)

_TAIL_ROLE = {
    "tail_freeze": "frozen",
    "tail_norm_only": "norm_only",
    "tail_noise_only": "pure_noise",
    "tail_norm_noise": "norm_noise",
    "tail_exact": "exact",
    "tail_projected": "projected",
}

EXPECTED_DIMENSIONS = {
    "tail_freeze": (264_537, 264_537, 264_537),
    "tail_norm_only": (39_852_633, 264_537, 264_537),
    "tail_noise_only": (264_537, 264_537, 39_852_633),
    "tail_norm_noise": (39_852_633, 264_537, 39_852_633),
    "tail_exact": (39_852_633, 39_852_633, 39_852_633),
    "tail_projected": (316_338, 316_338, 316_338),
}


def is_tail_mechanism_mode(mode: str) -> bool:
    return mode in TAIL_MECHANISM_MODES


def _roles(category: str, mode: str) -> Tuple[str, str, str, str, bool, bool]:
    """Return norm, release, noise, update, needs_backward, optimizer_member."""
    if category == "projected_core" or category == "bias":
        return "include", "data", "gaussian", "data", True, True
    if category == "small_regular_nonbias":
        return "exclude", "none", "none", "frozen", False, False
    if category != "large_tail":
        raise RuntimeError(f"Unknown experiment-3 category: {category}")
    role = _TAIL_ROLE[mode]
    return {
        "frozen": ("exclude", "none", "none", "frozen", False, False),
        "norm_only": ("include", "none", "none", "frozen", True, True),
        "pure_noise": ("exclude", "none", "gaussian", "pure_noise", False, True),
        "norm_noise": ("include", "none", "gaussian", "pure_noise", True, True),
        "exact": ("include", "data", "gaussian", "data", True, True),
        "projected": ("include", "data", "gaussian", "data", True, True),
    }[role]


def apply_tail_mechanism_mode(
    records: Sequence[MutableMapping[str, object]], mode: str
) -> None:
    if mode not in TAIL_MECHANISM_MODES:
        raise ValueError(f"Unsupported tail mechanism mode: {mode}")
    seen = set()
    for record in records:
        parameter = record["parameter"]
        if not isinstance(parameter, nn.Parameter):
            raise TypeError("Parameter record contains a non-Parameter")
        if id(parameter) in seen:
            raise RuntimeError("Duplicate canonical parameter object")
        seen.add(id(parameter))
        norm, release, noise, update, needs_backward, optimizer_member = _roles(
            str(record["category"]), mode
        )
        parameter.requires_grad_(needs_backward)
        record.update(
            requires_grad=needs_backward,
            norm_role=norm,
            release_role=release,
            noise_role=noise,
            update_role=update,
            optimizer_member=optimizer_member,
        )


def projected_entries_for_tail_mode(
    records: Sequence[Mapping[str, object]], mode: str
):
    if mode not in TAIL_MECHANISM_MODES:
        raise ValueError(mode)
    result = []
    for record in records:
        category = str(record["category"])
        projected = category == "projected_core" or (
            category == "large_tail" and mode == "tail_projected"
        )
        if projected and bool(record["requires_grad"]):
            result.append((str(record["parameter_name"]), record["parameter"]))
    return result


def _coordinate_cost(record: Mapping[str, object], rank: int) -> int:
    category = str(record["category"])
    if category == "projected_core":
        return rank * max(record["shape"])
    if category == "large_tail" and str(record.get("tail_role")) == "projected":
        return rank * max(record["shape"])
    return int(record["numel"])


def finalize_tail_mechanism_records(
    records: Sequence[MutableMapping[str, object]],
    optimizer_param_groups: Sequence[Mapping[str, object]],
    mode: str,
    rank: int,
) -> Dict[str, Dict[str, int]]:
    group_by_id = {}
    for group_index, group in enumerate(optimizer_param_groups):
        for parameter in group["params"]:
            if id(parameter) in group_by_id:
                raise RuntimeError("Optimizer contains duplicate parameter objects")
            group_by_id[id(parameter)] = (group_index, group)
    expected_ids = {
        id(record["parameter"])
        for record in records
        if bool(record["optimizer_member"])
    }
    if set(group_by_id) != expected_ids:
        raise RuntimeError("Optimizer membership does not match experiment-3 roles")

    for record in records:
        category = str(record["category"])
        record["tail_role"] = _TAIL_ROLE[mode] if category == "large_tail" else ""
        item = group_by_id.get(id(record["parameter"]))
        if item is None:
            record.update(
                optimizer_group=None,
                projection_impl="none",
                assigned_rank=None,
            )
        else:
            group_index, group = item
            record["optimizer_group"] = int(group_index)
            if "rank" in group:
                record["projection_impl"] = (
                    "implicit_activation_free"
                    if bool(group.get("implicit_projection", False))
                    else "historical_explicit_then_project"
                )
                record["assigned_rank"] = int(group["rank"])
            else:
                record["projection_impl"] = "exact_or_probe"
                record["assigned_rank"] = None

        cost = _coordinate_cost(record, rank)
        record["norm_coordinates"] = cost if record["norm_role"] == "include" else 0
        record["release_coordinates"] = cost if record["release_role"] == "data" else 0
        record["noise_update_coordinates"] = (
            cost if record["noise_role"] == "gaussian" else 0
        )
        # Compatibility with existing trainer summaries: this is the data-dependent release.
        record["carrier_coordinates"] = int(record["release_coordinates"])
        parameter = record["parameter"]
        parameter._s3e3_role = (
            _TAIL_ROLE[mode] if category == "large_tail" else "core"
        )
        parameter._s3e3_canonical_name = str(record["parameter_name"])

    summary = summarize_tail_mechanism_records(records)
    actual = (
        summary["norm"]["coordinates"],
        summary["release"]["coordinates"],
        summary["noise_update"]["coordinates"],
    )
    expected = EXPECTED_DIMENSIONS[mode]
    if rank == 1 and actual != expected:
        raise RuntimeError(f"Experiment-3 dimensions disagree: actual={actual}, expected={expected}")
    return summary


def summarize_tail_mechanism_records(records: Sequence[Mapping[str, object]]):
    keys = ("total", "active", "frozen", "optimizer", "norm", "release", "noise_update")
    summary = {key: {"tensors": 0, "coordinates": 0} for key in keys}
    for record in records:
        numel = int(record["numel"])
        summary["total"]["tensors"] += 1
        summary["total"]["coordinates"] += numel
        status = "active" if bool(record["requires_grad"]) else "frozen"
        summary[status]["tensors"] += 1
        summary[status]["coordinates"] += numel
        if bool(record.get("optimizer_member", False)):
            summary["optimizer"]["tensors"] += 1
            summary["optimizer"]["coordinates"] += numel
        for key, field in (
            ("norm", "norm_coordinates"),
            ("release", "release_coordinates"),
            ("noise_update", "noise_update_coordinates"),
        ):
            value = int(record.get(field, 0) or 0)
            if value:
                summary[key]["tensors"] += 1
                summary[key]["coordinates"] += value
    # Compatibility with the existing logging call.
    summary["private_carrier"] = dict(summary["release"])
    return summary


def validate_tail_mechanism_contract(
    records: Sequence[Mapping[str, object]], mode: str, rank: int = 1
):
    category_counts = {key: {"tensors": 0, "coordinates": 0} for key in EXPECTED_ROBERTA_SST2_CONTRACT}
    category_counts["total"] = {"tensors": len(records), "coordinates": sum(int(r["numel"]) for r in records)}
    for record in records:
        category = str(record["category"])
        category_counts[category]["tensors"] += 1
        category_counts[category]["coordinates"] += int(record["numel"])
    for key, expected in EXPECTED_ROBERTA_SST2_CONTRACT.items():
        if category_counts[key] != expected:
            raise RuntimeError(f"Experiment-3 model contract mismatch for {key}")
    if all("norm_coordinates" in record for record in records):
        summary = summarize_tail_mechanism_records(records)
        actual = tuple(summary[key]["coordinates"] for key in ("norm", "release", "noise_update"))
        if rank == 1 and actual != EXPECTED_DIMENSIONS[mode]:
            raise RuntimeError(f"Experiment-3 dimension contract mismatch: {actual}")
    return category_counts


def write_tail_role_manifest(records, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "parameter_name", "shape", "numel", "category", "shared_alias",
        "requires_grad", "optimizer_member", "norm_role", "release_role",
        "noise_role", "update_role", "tail_role", "optimizer_group",
        "projection_impl", "assigned_rank", "norm_coordinates",
        "release_coordinates", "noise_update_coordinates", "carrier_coordinates",
    ]
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({
                field: (
                    "x".join(str(value) for value in record[field])
                    if field == "shape" else record.get(field, "")
                )
                for field in fields
            })
