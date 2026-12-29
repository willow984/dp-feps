"""Prepare fixed common PubMed IDs with three independent tokenizers.

Only public benchmark source text is read. No model weights, gradients,
evaluation scores or private queries are used. This is deliberately separate
from every historical data builder. Existing generated output is never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MODELS = ("roberta-base", "roberta-large", "bert-base-uncased")
COUNTS = {"public_basis": 64, "public_train": 1024, "public_select": 256,
          "private_train": 1024, "confirmation": 1024}
HISTORY_SOURCE = "migration_delivery/20261002_4090/dpgrape_longrun_4090/data/"
CONFIRMATION_DOMAIN = "20261004-multimodel-confirmation-v1:"
REPLACEMENT_DOMAIN = "20261004-multimodel-ineligible-replacement-v1:"
MASK_DOMAIN = "20260929-pubmed-mask-v1:"
MAX_LENGTH = 128
TARGETS = 19


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def encoded_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def digest_ids(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def ordered(ids, domain):
    return sorted(ids, key=lambda key: (hashlib.sha256((domain + key).encode()).digest(), key))


def write_new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def eligible_positions(token_ids, tokenizer):
    special = set(tokenizer.all_special_ids)
    return [position for position in range(1, len(token_ids) - 1)
            if token_ids[position] not in special]


def make_record(key, source, token_ids, tokenizer):
    """Exactly 19 targets; pad only after hashing the unpadded source prefix."""
    eligible = eligible_positions(token_ids, tokenizer)
    if len(eligible) < TARGETS or len(token_ids) > MAX_LENGTH:
        raise ValueError("Ineligible common abstract: " + key)
    seed = int.from_bytes(hashlib.sha256((MASK_DOMAIN + key).encode()).digest()[:8], "big")
    positions = sorted(random.Random(seed).sample(eligible, TARGETS))
    masked = list(token_ids)
    targets = [masked[position] for position in positions]
    for position in positions:
        masked[position] = tokenizer.mask_token_id
    padding = MAX_LENGTH - len(masked)
    return {"id": key, "source_split": source["source_split"],
            "normalized_text_sha256": source["normalized_text_sha256"],
            "unmasked_prefix_sha256": encoded_hash(token_ids),
            "unpadded_length": len(token_ids),
            "input_ids": masked + [tokenizer.pad_token_id] * padding,
            "attention_mask": [1] * len(masked) + [0] * padding,
            "masked_positions": positions, "targets": targets,
            "loss_divisor": TARGETS}


def validate_record(record, tokenizer, *, vocab_size=None):
    ids = record["input_ids"]
    attention = record["attention_mask"]
    positions, targets = record["masked_positions"], record["targets"]
    size = record["unpadded_length"]
    if len(ids) != MAX_LENGTH or len(attention) != MAX_LENGTH:
        raise ValueError("Padded record must have exactly 128 positions")
    if not 2 <= size <= MAX_LENGTH or attention != [1] * size + [0] * (MAX_LENGTH - size):
        raise ValueError("Incorrect source length or padding attention")
    if ids[size:] != [tokenizer.pad_token_id] * (MAX_LENGTH - size):
        raise ValueError("Incorrect tokenizer-specific padding")
    if len(positions) != TARGETS or len(targets) != TARGETS or record["loss_divisor"] != TARGETS:
        raise ValueError("Expected exactly 19 targets and fixed loss divisor")
    if positions != sorted(set(positions)):
        raise ValueError("Mask positions must be sorted and unique")
    special = set(tokenizer.all_special_ids)
    # FastTokenizer.__len__ may construct the complete vocabulary dict. Cache
    # once per tokenizer during full preparation, not once per masked target.
    if vocab_size is None:
        vocab_size = len(tokenizer)
    restored = list(ids[:size])
    for position, target in zip(positions, targets):
        if not 0 < position < size - 1 or ids[position] != tokenizer.mask_token_id:
            raise ValueError("Invalid attended mask position")
        if target in special or not 0 <= target < vocab_size:
            raise ValueError("Target must be a non-special vocabulary token")
        restored[position] = target
    if encoded_hash(restored) != record["unmasked_prefix_sha256"]:
        raise ValueError("Source-prefix hash cannot be restored from masked targets")
    if [i for i, token in enumerate(ids) if token == tokenizer.mask_token_id] != positions:
        raise ValueError("Input mask positions differ from fixed targets")
    return True


def prepare(root):
    root = Path(root).resolve()
    output = root / "data"
    checks = root / "checks"
    material = root / "materials/pubmed"
    planned = [output / model / (split + ".json") for model in MODELS for split in COUNTS]
    planned += [output / "common_manifest.json", checks / "data_audit.json"]
    if any(path.exists() for path in planned):
        raise RuntimeError("Generated data/audit already exists; refusing overwrite")
    sys.path.insert(0, str(material))
    import pubmed_materials as pm
    started = time.monotonic()
    verification = pm.verify(material, retokenize=False)
    if verification["status"] != "passed":
        raise RuntimeError("Portable source verification failed: " + json.dumps(verification))
    source = pm.load_texts(material)
    source_ids = sorted(source)
    if len(source_ids) != 17500:
        raise RuntimeError("PubMed source count differs from 17500")

    from transformers import AutoTokenizer
    tokenizer_paths = {"roberta-base": material / "tokenizer_roberta_base",
                       "roberta-large": root / "materials/models/roberta-large",
                       "bert-base-uncased": root / "materials/models/bert-base-uncased"}
    tokenizers, tokens, prefixes, eligibility, tokenizer_info = {}, {}, {}, {}, {}
    for model, path in tokenizer_paths.items():
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        if tokenizer.mask_token_id is None or tokenizer.pad_token_id is None:
            raise ValueError("Missing mask or pad token: " + model)
        tokenizers[model] = tokenizer
        tokens[model], prefixes[model], eligibility[model] = {}, {}, {}
        for offset in range(0, len(source_ids), 128):
            keys = source_ids[offset:offset + 128]
            encoded = tokenizer([source[key]["text"] for key in keys], truncation=True,
                                max_length=MAX_LENGTH, add_special_tokens=True)["input_ids"]
            for key, ids in zip(keys, encoded):
                tokens[model][key] = ids
                prefixes[model][key] = encoded_hash(ids)
                eligibility[model][key] = len(eligible_positions(ids, tokenizer))
        tokenizer_info[model] = {"path": str(path.relative_to(root)),
                                "tokenizer_class": type(tokenizer).__name__,
                                "vocab_size": len(tokenizer),
                                "mask_token_id": tokenizer.mask_token_id,
                                "pad_token_id": tokenizer.pad_token_id,
                                "all_special_ids": tokenizer.all_special_ids,
                                "max_length": MAX_LENGTH, "add_special_tokens": True,
                                "source_abstracts_tokenized": len(source_ids),
                                "minimum_eligible_target_positions": min(eligibility[model].values()),
                                "abstracts_below_19_eligible_positions": sum(
                                    count < TARGETS for count in eligibility[model].values()),
                                "unique_prefix128_hashes": len(set(prefixes[model].values())),
                                "files_sha256": {p.name: sha(p) for p in sorted(path.iterdir())
                                                  if p.is_file() and p.suffix in {".json", ".txt"}
                                                  and p.name != "SNAPSHOT_PROVENANCE.json"}}
        print("TOKENIZED", model, "17500 original abstracts", flush=True)

    history = pm.read_json(material / "history/exclusions.json")
    excluded_ids = {row["id"] for row in history["records"]}
    excluded_texts = {source[key]["normalized_text_sha256"] for key in excluded_ids}
    excluded_prefixes = {model: {prefixes[model][key] for key in excluded_ids}
                         for model in MODELS}
    candidates = pm.read_json(material / "history/unused_source_candidates.json")["sources"]["train"]["ids"]
    if len(candidates) != 10645:
        raise ValueError("Fixed unused train candidate inventory differs from 10645")
    eligible_unused = [key for key in candidates if key not in excluded_ids
                       and source[key]["source_split"] == "train"
                       and source[key]["normalized_text_sha256"] not in excluded_texts
                       and all(eligibility[model][key] >= TARGETS
                               and prefixes[model][key] not in excluded_prefixes[model]
                               for model in MODELS)]

    used_ids, used_texts = set(), set()
    used_prefixes = {model: set() for model in MODELS}
    replacements = []
    chosen = {}

    def admissible(key):
        return key not in used_ids and source[key]["normalized_text_sha256"] not in used_texts \
            and all(eligibility[model][key] >= TARGETS and
                    prefixes[model][key] not in used_prefixes[model] for model in MODELS)

    def take(key):
        used_ids.add(key)
        used_texts.add(source[key]["normalized_text_sha256"])
        for model in MODELS:
            used_prefixes[model].add(prefixes[model][key])

    # Preserve inherited roles and order when all are jointly eligible. Replacement
    # depends only on text/hash validity, never on a score or trained checkpoint.
    fixed = {split: pm.load_historical_split(HISTORY_SOURCE + split + ".json", root=material)
             for split in COUNTS if split != "confirmation"}
    reserve_historical = {row["id"] for records in fixed.values() for row in records}
    for split, rows in fixed.items():
        if len(rows) != COUNTS[split]:
            raise ValueError("Historical split has unexpected capacity: " + split)
        chosen[split] = []
        for row in rows:
            key = row["id"]
            if not admissible(key):
                fallback = ordered((k for k in eligible_unused if k not in reserve_historical
                                    and source[k]["source_split"] == source[key]["source_split"]),
                                   REPLACEMENT_DOMAIN + split + ":")
                replacement = next((k for k in fallback if admissible(k)), None)
                if replacement is None:
                    raise ValueError("Cannot replace ineligible historical record: " + key)
                replacements.append({"split": split, "old_id": key, "new_id": replacement,
                                     "reason": "common-tokenizer eligibility or duplicate input"})
                key = replacement
            chosen[split].append(key)
            take(key)
    chosen["confirmation"] = []
    for key in ordered(eligible_unused, CONFIRMATION_DOMAIN):
        if not admissible(key):
            continue
        chosen["confirmation"].append(key)
        take(key)
        if len(chosen["confirmation"]) == COUNTS["confirmation"]:
            break
    if any(len(chosen[split]) != capacity for split, capacity in COUNTS.items()):
        raise ValueError("Insufficient common, isolated PubMed records")
    if set(chosen["confirmation"]) & excluded_ids:
        raise ValueError("New confirmation IDs overlap historical exclusions")

    # Recheck every generated record and every cross-split hash after materializing.
    files = {}
    for model in MODELS:
        tokenizer = tokenizers[model]
        model_seen_ids, model_seen_texts, model_seen_prefixes = set(), set(), set()
        for split, keys in chosen.items():
            records = [make_record(key, source[key], tokens[model][key], tokenizer) for key in keys]
            for record in records:
                validate_record(record, tokenizer, vocab_size=tokenizer_info[model]["vocab_size"])
                if record["id"] in model_seen_ids or record["normalized_text_sha256"] in model_seen_texts \
                        or record["unmasked_prefix_sha256"] in model_seen_prefixes:
                    raise ValueError("Generated cross-split duplicate: " + model + "/" + split)
                model_seen_ids.add(record["id"])
                model_seen_texts.add(record["normalized_text_sha256"])
                model_seen_prefixes.add(record["unmasked_prefix_sha256"])
            path = output / model / (split + ".json")
            write_new_json(path, records)
            files[str(path.relative_to(root))] = {"sha256": sha(path), "bytes": path.stat().st_size,
                                                 "model": model, "split": split, "records": len(records),
                                                 "target_tokens": len(records) * TARGETS,
                                                 "padded_records": sum(r["unpadded_length"] < MAX_LENGTH
                                                                       for r in records),
                                                 "ordered_ids_sha256": digest_ids(keys)}
            print("PREPARED", model, split, len(records), "records", flush=True)
    split_info = {split: {"count": len(keys), "ids": keys,
                          "ordered_ids_sha256": digest_ids(keys),
                          "source_splits": sorted({source[key]["source_split"] for key in keys}),
                          "inherited_original_order": split != "confirmation" and not
                          any(r["split"] == split for r in replacements),
                          "fresh_historical_exclusion": split == "confirmation"}
                  for split, keys in chosen.items()}
    manifest = {"version": 1, "experiment": "18_multimodel_multitask_20261004",
                "status": "complete", "data_only": True, "models": MODELS,
                "common_id_splits": split_info, "tokenizers": tokenizer_info, "files": files,
                "preparation_code_sha256": sha(Path(__file__)),
                "portable_materials_manifest_sha256": sha(material / "manifest.json"),
                "historical_split_maps_sha256": sha(material / "history/splits.json"),
                "history_exclusions_sha256": sha(material / "history/exclusions.json"),
                "unused_source_inventory_sha256": sha(material / "history/unused_source_candidates.json"),
                "historical_excluded_ids": len(excluded_ids),
                "unused_train_inventory_count": len(candidates),
                "three_tokenizer_eligible_unused_train_count": len(eligible_unused),
                "confirmation_selection": {"rule": "SHA256(domain + ID) ascending, then ID; reject cross-split ID, normalized text, and prefix duplicates for all three tokenizers",
                                           "domain": CONFIRMATION_DOMAIN,
                                           "source": "historically unused train, not unused dev",
                                           "selected_count": COUNTS["confirmation"],
                                           "reused_validation_set": False,
                                           "selected_before_any_model_run": True},
                "mask": {"target_count": TARGETS, "seed_domain": MASK_DOMAIN,
                         "seed": "first eight SHA256 bytes, big endian",
                         "sampling": "random.Random(seed).sample(non-special interior token positions, 19), sorted",
                         "replacement": "all 19 targets become tokenizer.mask_token_id",
                         "fixed_per_abstract_per_tokenizer": True, "loss_divisor": TARGETS},
                "padding": {"length": MAX_LENGTH, "pad_id": "tokenizer-specific",
                            "attention": "original positions 1, right-padding 0",
                            "prefix_hash": "unpadded unmasked token IDs, including original special tokens; never includes padding"},
                "replacements": replacements, "model_weights_loaded": False,
                "gpu_used": False, "evaluation_scores_read": False,
                "elapsed_seconds": time.monotonic() - started}
    write_new_json(output / "common_manifest.json", manifest)
    audit = {"status": "passed", "source_verification": verification,
             "tokenized_abstracts_per_model": len(source_ids), "models": list(MODELS),
             "prepared_records_per_model": sum(COUNTS.values()),
             "prepared_records_total": len(MODELS) * sum(COUNTS.values()),
             "all_records_have_19_non_special_targets": True,
             "all_inputs_padded_to_128_with_correct_attention": True,
             "all_targets_restore_unpadded_source_prefix_hash": True,
             "common_ids_and_order_across_models": True,
             "cross_split_id_collisions": 0, "cross_split_normalized_text_collisions": 0,
             "cross_split_prefix128_collisions": {model: 0 for model in MODELS},
             "confirmation_historical_id_collisions": 0,
             "confirmation_historical_normalized_text_collisions": 0,
             "confirmation_historical_prefix128_collisions": {model: 0 for model in MODELS},
             "confirmation_source": "unused train", "confirmation_reused": False,
             "historical_id_replacements": replacements, "data_manifest_sha256": sha(output / "common_manifest.json"),
             "model_weights_loaded": False, "gpu_used": False, "evaluation_scores_read": False,
             "elapsed_seconds": time.monotonic() - started}
    write_new_json(checks / "data_audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    prepare(args.root)


if __name__ == "__main__":
    main()
