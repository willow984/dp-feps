"""No raw gradient access. Bounded scratch for actual parameter-write audit."""
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

TAIL_NAMES = (
    "roberta.embeddings.word_embeddings.weight",
    "roberta.embeddings.position_embeddings.weight",
    "lm_head.dense.weight",
)
SCALES = (.01, .1, 1.)
CHUNK_ELEMENTS = 262144


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_options(args):
    mode = getattr(args, "tail_step_control", "legacy")
    if mode not in ("legacy", "rms_matched"):
        raise ValueError("Unknown tail step controller")
    if mode == "legacy":
        return
    if (args.private_carrier_mode not in ("tail_exact", "tail_projected")
            or args.tail_update_multiplier != 1 or args.weight_decay != 0
            or args.tail_mechanism_non_private or args.tail_scale_public_probe
            or args.tail_rms_scale not in SCALES or not args.dpgrape
            or args.tail_scale_result_dir in (None, "", "disabled")):
        raise ValueError("Invalid RMS-matched configuration or double scaling")
    load_reference(args.tail_rms_reference_file)


def load_reference(path):
    doc = json.loads(Path(path).read_text())
    if doc.get("status") != "locked" or set(doc.get("b", {})) != set(TAIL_NAMES):
        raise ValueError("Invalid public RMS reference")
    if not all(math.isfinite(v) and v > 0 for v in doc["b"].values()):
        raise ValueError("Reference RMS must be finite and positive")
    return doc


def attach_controller(args, records, optimizer):
    """Call AFTER make_private and the legacy scale audit, never before wrapping."""
    if getattr(args, "tail_step_control", "legacy") == "legacy":
        return None
    validate_options(args)
    original = getattr(optimizer, "original_optimizer", None)
    if original is None or not getattr(optimizer, "s4_enabled", False):
        raise RuntimeError("RMS control requires the initialized DP wrapper and scale audit")
    if getattr(original, "s5_control", None) is not None:
        raise RuntimeError("RMS controller already attached")
    control = TailRMSControl(records, args.tail_rms_scale,
                             args.tail_rms_reference_file, args.tail_scale_result_dir)
    original.s5_control = control
    return control


def chunks(p, direction):
    if p.shape != direction.shape or p.ndim != 2 or p.dtype != torch.float32:
        raise RuntimeError("RMS controller requires same-shaped FP32 matrices")
    rows = max(1, CHUNK_ELEMENTS // p.shape[1])
    for start in range(0, p.shape[0], rows):
        count = min(rows, p.shape[0] - start)
        yield p.narrow(0, start, count), direction.narrow(0, start, count)


@torch.no_grad()
def apply_update(p, direction, step_size, lr, b, scale):
    """Apply -step_size * direction, normalized only after Adam/project-back."""
    if any(not math.isfinite(x) or x < 0 for x in (step_size, lr)):
        raise RuntimeError("Invalid optimizer step size")
    if not math.isfinite(b) or b <= 0 or scale not in SCALES:
        raise RuntimeError("Invalid target scale")
    norm_sq = torch.zeros((), dtype=torch.float64, device=p.device)
    for _, d in chunks(p, direction):
        norm_sq.add_(d.double().square().sum())
    proposal = math.sqrt(float(norm_sq) / p.numel()) * step_size
    target = scale * lr * b
    if not math.isfinite(proposal):
        raise RuntimeError("Nonfinite post-Adam proposal")
    if target == 0:
        factor = 0.
    else:
        if proposal <= 1e-12:
            raise RuntimeError("Degenerate post-Adam proposal")
        factor = target / proposal
        if not math.isfinite(factor) or factor > 1e4:
            raise RuntimeError("Excessive RMS scale factor; refusing silent capping")
    applied_size = step_size * factor
    proposal_error = abs(proposal * factor / target - 1) if target else 0.
    actual_sq = torch.zeros_like(norm_sq)
    # At most one small parameter chunk and difference, never full snapshots.
    for part, d in chunks(p, direction):
        before = part.detach().clone()
        part.add_(d, alpha=-applied_size)
        delta = part - before
        actual_sq.add_(delta.double().square().sum())
    actual = math.sqrt(float(actual_sq) / p.numel())
    error = abs(actual / target - 1) if target else actual
    if not math.isfinite(actual) or error > .01 or proposal_error > 1e-5:
        raise RuntimeError(f"Actual RMS mismatch: target={target}, actual={actual}, error={error}")
    return dict(proposal_rms=proposal, target_rms=target, actual_rms=actual,
                scale_factor=factor, relative_error=error,
                proposal_relative_error=proposal_error, base_lr=lr)


class TailRMSControl:
    def __init__(self, records, scale, reference_path, result_dir):
        doc = load_reference(reference_path)
        if scale not in SCALES:
            raise ValueError("Unregistered RMS scale")
        tail = [r for r in records if r["category"] == "large_tail"]
        if (len(tail) != 3 or len({id(r["parameter"]) for r in tail}) != 3
                or {r["parameter_name"] for r in tail} != set(TAIL_NAMES)
                or any(r["update_role"] == "frozen" for r in tail)):
            raise ValueError("Missing/duplicate/frozen canonical tail")
        self.by_id = {id(r["parameter"]): r["parameter_name"] for r in tail}
        self.scale, self.b = scale, doc["b"]
        self.reference_sha = sha256(reference_path)
        self.path = Path(result_dir)
        self.seen, self.max_error = set(), 0.
        self.stream = (self.path / "tail_rms_steps.csv").open("x", newline="")
        self.writer = None

    def handles(self, p):
        return id(p) in self.by_id

    def apply(self, p, direction, step_size, lr, step):
        name = self.by_id[id(p)]
        key = (int(step), name)
        if key in self.seen:
            raise RuntimeError("Duplicate canonical tail write")
        metrics = apply_update(p, direction, step_size, lr, self.b[name], self.scale)
        row = dict(step=int(step), parameter_name=name, alpha=self.scale, **metrics)
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.stream.flush()
        self.seen.add(key)
        self.max_error = max(self.max_error, metrics["relative_error"])

    def finalize(self, steps):
        self.stream.close()
        expected = {(s, n) for s in range(1, steps + 1) for n in TAIL_NAMES}
        if self.seen != expected:
            raise RuntimeError("Incomplete RMS-matched parameter writes")
        doc = dict(status="pass", steps=steps, rows=len(self.seen), alpha=self.scale,
                   reference_sha256=self.reference_sha, max_relative_error=self.max_error,
                   scratch_chunk_elements=CHUNK_ELEMENTS,
                   source="post_noise_post_adam_actual_parameter_write")
        (self.path / "tail_rms_audit.json").write_text(json.dumps(doc, indent=2) + "\n")
        return doc
