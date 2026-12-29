"""G20 public 3GPP efficiency measurement with one isolated worker per setting."""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tgpp/code"))

from g16_common import data_path, read_json
from g16_dp import Trainer
from g16_model import Gpt2DP, record_keys
from g16_roberta import RobertaDP

G17 = ROOT.parent / "dpgrape_g17_plugins_large_claude_20261207"
QWEN = ROOT.parent / "dpgrape_g19_qwen_claude_20261210"


def qwen_model(method, row):
    sys.path.insert(0, str(QWEN / "code"))
    from g14_model import QwenDP, batch

    class QwenTokenModel(QwenDP):
        def __init__(self):
            super().__init__(method, "TGPP", row)

        def record_loss(self, tensors, record, key):
            return QwenDP.record_loss(self, tensors, *record, key)

        def record_output(self, tensors, record):
            return QwenDP.record_output(self, tensors, *record)

    QwenTokenModel.batch = staticmethod(batch)
    return QwenTokenModel()


MODELS = {"rb": RobertaDP, "rl": RobertaDP, "gpt2": Gpt2DP, "qwen": qwen_model}
LABELS = {"rb": "RoBERTa-base", "rl": "RoBERTa-large", "gpt2": "GPT-2", "qwen": "Qwen2.5-0.5B"}
DTYPES = {"fp64": torch.float64, "fp32": torch.float32}
METHODS = ("adam", "lora", "grape", "frozen", "feps", "adam_feps", "lora_feps", "grape_feps")
TOTALS = {
    "rb": (124697433, 294912, 41532249, 319833, 319865, 86093945, 294944, 2928761),
    "rl": (355412057, 786432, 58140761, 766041, 766073, 303940729, 786464, 6669433),
    "gpt2": (124439808, 294912, 41274624, 249600, 249632, 85842464, 294944, 2677280),
    "qwen": (494032768, 540672, 143185792, 577536, 577568, 357898144, 540704, 7051168),
}


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S %Z"), message, flush=True)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n")


def configs():
    return read_json(ROOT / "configs.json")


def counts(model, row):
    grouped = model.counts()
    expected = TOTALS[row["model"]][METHODS.index(row["method"])]
    if sum(grouped.values()) != expected:
        raise ValueError(f"Coordinate count mismatch: {row['model']} {row['method']} {grouped}")
    vocab = sum(value.numel() for name, value in model.theta.items()
                if name in ("T:wte.weight", "T:roberta.embeddings.word_embeddings.weight", "H:A"))
    return {"block_coordinates": expected - vocab, "vocab_coordinates": vocab,
            "dp_coordinates": expected, "clipping_group_coordinates": grouped}


def public_rows(model):
    path = QWEN / "data/TGPP/public_train.json" if model == "qwen" else data_path(model) / "public_train.json"
    rows = read_json(path)
    other = read_json(data_path("gpt2" if model != "gpt2" else "rb") / "public_train.json")
    assert [r["id"] for r in rows] == [r["id"] for r in other]  # public document alignment
    if len(rows) < 256 or any(len(r["input_ids"]) != 128 for r in rows[:256]):
        raise ValueError("Expected at least 256 public records of length 128")
    return rows


def setup():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(13)
    gpu = torch.cuda.current_device()
    info = subprocess.check_output(
        ["timeout", "10", "nvidia-smi", "--query-gpu=index,name,uuid,driver_version",
         "--format=csv,noheader"], text=True,
    )
    return {"gpu_index": int(os.environ["CUDA_VISIBLE_DEVICES"]), "gpu_name": torch.cuda.get_device_name(gpu),
            "gpu_report": info.strip().splitlines(), "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda, "parameter_dtype": "fp32", "tf32": False}


def timed_step(trainer, rows):
    torch.cuda.synchronize()
    start = time.perf_counter()
    trainer.step(rows)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def worker(row, precision):
    environment = setup()
    dtype = DTYPES[precision]
    rows = public_rows(row["model"])
    model = MODELS[row["model"]](row["method"], row)
    coordinate_counts = counts(model, row)
    trainer = Trainer(model, dict(row, microbatch=1), accumulation_dtype=dtype)
    timed_step(trainer, rows[:64])
    torch.cuda.reset_peak_memory_stats()
    memory_steps = []
    for _ in range(3):
        seconds = timed_step(trainer, rows[:64])
        memory_steps.append({"seconds": seconds,
                             "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                             "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30})
    memory_peak = max(s["peak_allocated_gib"] for s in memory_steps)
    reserved_peak = max(s["peak_reserved_gib"] for s in memory_steps)
    trainer.mb = row["microbatch"]
    for _ in range(2):
        timed_step(trainer, rows[:256])
    torch.cuda.reset_peak_memory_stats()
    speed_seconds = [timed_step(trainer, rows[:256]) for _ in range(5)]
    return {
        "model": LABELS[row["model"]], "model_key": row["model"], "method": row["method"],
        "accumulation": precision, **coordinate_counts,
        "memory_microbatch": 1, "memory_records_per_step": 64, "memory_warmup_steps": 1,
        "memory_measured_steps": 3, "peak_allocated_gib": memory_peak,
        "peak_reserved_gib": reserved_peak, "memory_steps": memory_steps,
        "speed_microbatch": row["microbatch"], "speed_records_per_step": 256,
        "speed_warmup_steps": 2, "speed_measured_steps": 5, "speed_step_seconds": speed_seconds,
        "mean_step_seconds": statistics.mean(speed_seconds),
        "seconds_per_1000_records": statistics.mean(speed_seconds) * 1000 / 256,
        "speed_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "speed_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "public_document_ids": [r["id"] for r in rows[:256]], "config": row,
        "environment": environment, "pid": os.getpid(),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


def validate(model_key):
    setup()
    row = next(r for r in configs() if r["model"] == model_key and r["method"] == "feps")
    frozen_row = next(r for r in configs() if r["model"] == model_key and r["method"] == "frozen")
    full = MODELS[model_key]("feps", row)
    frozen = MODELS[model_key]("frozen", frozen_row)
    counts(full, row)
    counts(frozen, frozen_row)
    if full.counts()["block"] != frozen.counts()["block"] or set(full.theta) - set(frozen.theta) != {"H:A"}:
        raise ValueError("Frozen coordinates differ from FEPS block coordinates")
    for name in frozen.theta:
        if not torch.equal(full.theta[name], frozen.theta[name]):
            raise ValueError(f"Frozen initialization mismatch: {name}")
    rows = public_rows(model_key)[:2]
    full.net.eval()
    frozen.net.eval()
    error = 0.
    for record in rows:
        b = frozen.batch([record], frozen.E0.device)
        single = tuple(x[0] for x in b)
        a = frozen.record_output(frozen.theta, single)[0]
        b = full.record_output(full.theta, single)[0]
        error = max(error, abs(float(a-b)))
    original_spec = importlib.util.spec_from_file_location("g17_original_dp", G17 / "tgpp/code/g16_dp.py")
    original = importlib.util.module_from_spec(original_spec)
    original_spec.loader.exec_module(original)
    trainer = Trainer(frozen, dict(frozen_row, microbatch=1))
    reference = original.Trainer(frozen, dict(frozen_row, microbatch=1))
    frozen.net.train()
    result, _ = trainer.clipped_sum(rows)
    expected, _ = reference.clipped_sum(rows)
    fp64_error = max(float((result[k]-expected[k]).abs().max()) for k in result)
    trainer32 = Trainer(frozen, dict(frozen_row, microbatch=1), accumulation_dtype=torch.float32)
    result32, _ = trainer32.clipped_sum(rows)
    error32 = max(float((result32[k].double()-result[k]).abs().max()) for k in result)
    if error > 1e-5 or fp64_error != 0 or error32 > 1e-6:
        raise ValueError(f"Frozen/accumulation mismatch: {error} {fp64_error} {error32}")
    if not all(x.dtype == torch.float32 for x in result32.values()):
        raise ValueError("Expected fp32 accumulation tensors")
    value = {"model": model_key, "forward_max_abs_error": error,
             "fp64_vs_G17_max_abs_error": fp64_error, "fp32_vs_fp64_max_abs_error": error32}
    dump(ROOT / "measurements" / f"validation_{model_key}.json", value)
    log(value)


def old_table():
    table_dir = Path("/home/ly/projects/H32_1022/1110_ACL_paper/tables")
    import re
    text = (table_dir / "layer3_efficiency.tex").read_text() + (table_dir / "plugin_efficiency.tex").read_text()
    old = {}
    keys = {"DP-Adam": "adam", "DP-LoRA": "lora", "DP-GRAPE": "grape",
            "冻结词嵌入": "frozen", "DP-FEPS": "feps", "+DP-FEPS": None}
    current = None
    for line in text.splitlines():
        if "&" not in line:
            continue
        line = re.sub(r"\\textbf\{([^}]+)\}", r"\1", line)
        label = line.split("&")[0].strip()
        values = re.findall(r"(?<![\d.])([\d,]+\.\d+|\d{1,3}(?:,\d{3})+)(?![\d.])", line)
        if label in ("DP-Adam", "DP-LoRA", "DP-GRAPE"):
            current = keys[label]
        if label.startswith("冻结"):
            method = "frozen"
        elif label.startswith("DP-FEPS"):
            method = "feps"
        elif label in ("DP-Adam", "DP-LoRA", "DP-GRAPE"):
            method = keys[label]
        elif "+DP-FEPS" in line:
            method = current + "_feps"
        else:
            continue
        if len(values) != 4:
            raise ValueError(f"Cannot parse old efficiency row: {line}")
        for model, count, peak in zip(("rb", "rl"), values[::2], values[1::2]):
            old[model, method] = int(count.replace(",", "")), float(peak)
    return old


def aggregate():
    results = [read_json(ROOT / "measurements" / f"{row['model']}_{row['method']}_{p}.json")
               for row in configs() for p in DTYPES]
    old = old_table()
    for result in results:
        key = result["model_key"], result["method"]
        if key in old:
            coordinates, peak = old[key]
            if result["dp_coordinates"] != coordinates:
                raise ValueError(f"Old-table coordinate mismatch: {key}")
            result["old_peak_allocated_gib"] = peak
            result["delta_from_old_gib"] = result["peak_allocated_gib"] - peak
    dump(ROOT / "results.json", results)
    fields = ["model", "method", "accumulation", "block_coordinates", "vocab_coordinates",
              "dp_coordinates", "peak_allocated_gib", "peak_reserved_gib",
              "speed_microbatch", "mean_step_seconds", "seconds_per_1000_records",
              "speed_peak_allocated_gib", "speed_peak_reserved_gib",
              "old_peak_allocated_gib", "delta_from_old_gib"]
    with (ROOT / "results.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    log(f"AGGREGATE {len(results)} settings")


def run_all(gpu, model):
    pid_path = ROOT / ("pids.json" if model is None else f"pids_{model}.json")
    pids = {"queue_pid": os.getpid(), "gpu": gpu, "workers": []}
    dump(pid_path, pids)
    for index, row in enumerate(configs()):
        if model is not None and row["model"] != model:
            continue
        for precision in DTYPES:
            tag = f"{row['model']}_{row['method']}_{precision}"
            with (ROOT / "logs" / f"{tag}.log").open("x") as output:
                process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--worker", str(index),
                     "--accumulation", precision], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                    stdout=output, stderr=subprocess.STDOUT,
                )
                pids["workers"].append({"pid": process.pid, "tag": tag})
                dump(pid_path, pids)
                log(f"START {tag} PID {process.pid}")
                status = process.wait()
            if status:
                raise SystemExit(f"Worker failed: {tag}, status {status}")
            value = read_json(ROOT / "measurements" / f"{tag}.json")
            log(f"END {tag}: {value['peak_allocated_gib']:.3f} GiB, "
                f"{value['seconds_per_1000_records']:.3f} s/1000 records")
    aggregate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--accumulation", choices=DTYPES)
    parser.add_argument("--validate", choices=MODELS)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    if args.validate:
        validate(args.validate)
    elif args.worker is not None:
        row = configs()[args.worker]
        value = worker(row, args.accumulation)
        dump(ROOT / "measurements" / f"{row['model']}_{row['method']}_{args.accumulation}.json", value)
    elif args.aggregate:
        aggregate()
    else:
        run_all(args.gpu, args.model)


if __name__ == "__main__":
    main()
