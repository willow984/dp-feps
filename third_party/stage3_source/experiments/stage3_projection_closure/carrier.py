"""Parameter routing and auditable carrier accounting for experiment 2.

The experiment keeps the original 72 encoder projections unchanged and closes
the large residual carrier with three additional projected tensors.  The
classification is name-based only after an exact RoBERTa/SST-2 contract check;
unknown architectures fail closed under ``strict_contract``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Sequence, Tuple

from torch import nn


PRIVATE_CARRIER_MODES = frozenset(
    {
        "current",
        "current_alias_corrected",
        "bpc",
        "projected_only",
        "bias_only",
        "closure_core",
        "closure_bias",
        "closure_full_small",
    }
)

LARGE_TAIL_NAMES = frozenset(
    {
        "roberta.embeddings.word_embeddings.weight",
        "roberta.embeddings.position_embeddings.weight",
        "lm_head.dense.weight",
    }
)

EXPECTED_ROBERTA_SST2_CONTRACT = {
    "total": {"tensors": 202, "coordinates": 124_697_433},
    "projected_core": {"tensors": 72, "coordinates": 84_934_656},
    "large_tail": {"tensors": 3, "coordinates": 39_588_096},
    "bias": {"tensors": 100, "coordinates": 153_945},
    "small_regular_nonbias": {"tensors": 27, "coordinates": 20_736},
}

EXPECTED_ACTIVE = {
    "current": {"tensors": 202, "coordinates": 124_697_433},
    "current_alias_corrected": {"tensors": 202, "coordinates": 124_697_433},
    "bpc": {"tensors": 172, "coordinates": 85_088_601},
    "projected_only": {"tensors": 72, "coordinates": 84_934_656},
    "bias_only": {"tensors": 100, "coordinates": 153_945},
    "closure_core": {"tensors": 75, "coordinates": 124_522_752},
    "closure_bias": {"tensors": 175, "coordinates": 124_676_697},
    "closure_full_small": {"tensors": 202, "coordinates": 124_697_433},
}

PROJECTED_CATEGORIES = frozenset({"projected_core", "large_tail"})


def _is_bias_name(parameter_name: str) -> bool:
    return parameter_name.rsplit(".", 1)[-1] == "bias"


def build_parameter_records(
    eligible_named_parameters: Sequence[Tuple[str, nn.Parameter]],
    projected_entries: Sequence[Tuple[str, nn.Parameter]],
) -> List[MutableMapping[str, object]]:
    """Classify the complete pre-mask training set without changing it."""
    core_name_by_id = {id(parameter): name for name, parameter in projected_entries}
    if len(core_name_by_id) != len(projected_entries):
        raise RuntimeError("Core projected entries contain duplicate objects")

    eligible_ids = {id(parameter) for _, parameter in eligible_named_parameters}
    if set(core_name_by_id) - eligible_ids:
        raise RuntimeError("Core projected entries are not a subset of eligible parameters")

    records: List[MutableMapping[str, object]] = []
    seen_ids = set()
    for parameter_name, parameter in eligible_named_parameters:
        parameter_id = id(parameter)
        if parameter_id in seen_ids:
            raise RuntimeError(f"Duplicate eligible parameter object: {parameter_name}")
        seen_ids.add(parameter_id)
        if parameter_id in core_name_by_id:
            if core_name_by_id[parameter_id] != parameter_name:
                raise RuntimeError("Core projection name disagrees with named_parameters")
            category = "projected_core"
        elif parameter_name in LARGE_TAIL_NAMES:
            category = "large_tail"
        elif _is_bias_name(parameter_name):
            category = "bias"
        else:
            category = "small_regular_nonbias"
        records.append(
            {
                "parameter_name": parameter_name,
                "parameter": parameter,
                "shape": tuple(parameter.shape),
                "numel": int(parameter.numel()),
                "category": category,
                "eligible_before_mask": True,
                "requires_grad": bool(parameter.requires_grad),
                "optimizer_group": None,
                "update_path": None,
                "projection_impl": None,
                "shared_alias": (
                    "lm_head.decoder.weight"
                    if parameter_name == "roberta.embeddings.word_embeddings.weight"
                    else ""
                ),
                "assigned_rank": None,
                "carrier_coordinates": None,
            }
        )
    return records


def _active_categories(mode: str) -> frozenset[str]:
    if mode not in PRIVATE_CARRIER_MODES:
        raise ValueError(
            f"Unsupported private carrier mode {mode!r}; expected one of {sorted(PRIVATE_CARRIER_MODES)}"
        )
    return {
        "current": frozenset({"projected_core", "large_tail", "bias", "small_regular_nonbias"}),
        "current_alias_corrected": frozenset({"projected_core", "large_tail", "bias", "small_regular_nonbias"}),
        "bpc": frozenset({"projected_core", "bias"}),
        "projected_only": frozenset({"projected_core"}),
        "bias_only": frozenset({"bias"}),
        "closure_core": frozenset({"projected_core", "large_tail"}),
        "closure_bias": frozenset({"projected_core", "large_tail", "bias"}),
        "closure_full_small": frozenset({"projected_core", "large_tail", "bias", "small_regular_nonbias"}),
    }[mode]


def _is_projected(record: Mapping[str, object], mode: str) -> bool:
    category = str(record["category"])
    if category == "projected_core":
        return mode != "bias_only"
    return category == "large_tail" and mode.startswith("closure_")


def apply_private_carrier_mode(
    records: Sequence[MutableMapping[str, object]], mode: str
) -> None:
    active_categories = _active_categories(mode)
    for record in records:
        parameter = record["parameter"]
        if not isinstance(parameter, nn.Parameter):
            raise TypeError("Parameter record contains a non-Parameter object")
        active = str(record["category"]) in active_categories
        parameter.requires_grad_(active)
        record["requires_grad"] = active


def projected_entries_from_records(
    records: Sequence[Mapping[str, object]], mode: str
) -> List[Tuple[str, nn.Parameter]]:
    entries = []
    for record in records:
        if bool(record["requires_grad"]) and _is_projected(record, mode):
            entries.append((str(record["parameter_name"]), record["parameter"]))
    return entries


def summarize_parameter_records(
    records: Sequence[Mapping[str, object]],
) -> Dict[str, Dict[str, int]]:
    keys = [
        "total", "projected_core", "large_tail", "bias", "small_regular_nonbias",
        "active", "frozen", "private_carrier",
    ]
    summary = {key: {"tensors": 0, "coordinates": 0} for key in keys}
    for record in records:
        category = str(record["category"])
        numel = int(record["numel"])
        summary["total"]["tensors"] += 1
        summary["total"]["coordinates"] += numel
        summary[category]["tensors"] += 1
        summary[category]["coordinates"] += numel
        status = "active" if bool(record["requires_grad"]) else "frozen"
        summary[status]["tensors"] += 1
        summary[status]["coordinates"] += numel
        carrier_coordinates = record.get("carrier_coordinates")
        if bool(record["requires_grad"]) and carrier_coordinates is not None:
            summary["private_carrier"]["tensors"] += 1
            summary["private_carrier"]["coordinates"] += int(carrier_coordinates)
    return summary


def validate_roberta_sst2_contract(
    records: Sequence[Mapping[str, object]], mode: str
) -> Dict[str, Dict[str, int]]:
    summary = summarize_parameter_records(records)
    for category, expected in EXPECTED_ROBERTA_SST2_CONTRACT.items():
        if summary[category] != expected:
            raise RuntimeError(
                f"RoBERTa/SST-2 closure contract mismatch for {category}: "
                f"actual={summary[category]}, expected={expected}"
            )
    if summary["active"] != EXPECTED_ACTIVE[mode]:
        raise RuntimeError(
            f"Active parameter contract mismatch for mode={mode}: "
            f"actual={summary['active']}, expected={EXPECTED_ACTIVE[mode]}"
        )
    return summary


def finalize_parameter_records(
    records: Sequence[MutableMapping[str, object]],
    optimizer_param_groups: Sequence[Mapping[str, object]],
    mode: str | None = None,
) -> Dict[str, Dict[str, int]]:
    group_by_id = {}
    for group_index, group in enumerate(optimizer_param_groups):
        for parameter in group["params"]:
            if id(parameter) in group_by_id:
                raise RuntimeError("Optimizer contains a duplicate parameter object")
            group_by_id[id(parameter)] = (group_index, group)
    active_ids = {id(r["parameter"]) for r in records if bool(r["requires_grad"])}
    if set(group_by_id) != active_ids:
        raise RuntimeError("Optimizer parameter set does not equal the active carrier set")

    for record in records:
        item = group_by_id.get(id(record["parameter"]))
        if item is None:
            record.update(
                optimizer_group=None, update_path="frozen", projection_impl="none",
                assigned_rank=None, carrier_coordinates=0,
            )
            continue
        group_index, group = item
        record["optimizer_group"] = int(group_index)
        if "rank" in group:
            if mode is not None and not _is_projected(record, mode):
                raise RuntimeError(f"Unexpected projected parameter: {record['parameter_name']}")
            rank = int(group["rank"])
            record["update_path"] = "projected_private_adam"
            record["projection_impl"] = (
                "implicit_activation_free" if bool(group.get("implicit_projection", False))
                else "historical_explicit_then_project"
            )
            record["assigned_rank"] = rank
            record["carrier_coordinates"] = rank * max(record["shape"])
        else:
            if mode is not None and _is_projected(record, mode):
                raise RuntimeError(f"Projected parameter lacks rank group: {record['parameter_name']}")
            record["update_path"] = "exact_private_adam"
            record["projection_impl"] = "exact"
            record["assigned_rank"] = None
            record["carrier_coordinates"] = int(record["numel"])
    return summarize_parameter_records(records)


def write_parameter_manifest(
    records: Sequence[Mapping[str, object]], output_path: str | Path
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "parameter_name", "shape", "numel", "category", "shared_alias",
        "eligible_before_mask", "requires_grad", "optimizer_group", "update_path",
        "projection_impl", "assigned_rank", "carrier_coordinates",
    ]
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    field: (
                        "x".join(str(value) for value in record[field])
                        if field == "shape" else record[field]
                    )
                    for field in fields
                }
            )
