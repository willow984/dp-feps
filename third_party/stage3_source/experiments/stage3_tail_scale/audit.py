"""Read-only CPU displacement audit; full update inspection is PUBLIC-only."""
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

MODES = {"tail_freeze", "tail_exact", "tail_projected"}
GRID = (0.01, 0.1, 1.0)


def enabled(value):
    return value not in (None, "", "disabled")


def validate_options(args):
    gamma = float(args.tail_update_multiplier)
    if not math.isfinite(gamma) or gamma not in GRID:
        raise ValueError("Formal tail multiplier must be one of 0.01, 0.1, 1")
    active = enabled(args.tail_scale_result_dir)
    if not active:
        if gamma != 1 or args.tail_scale_public_probe:
            raise ValueError("Non-default tail scale requires an audit result directory")
        return
    if args.private_carrier_mode not in MODES or not args.dpgrape:
        raise ValueError("Tail scale requires DP-GRAPE freeze/exact/projected routing")
    if args.private_carrier_mode == "tail_freeze" and gamma != 1:
        raise ValueError("Freeze has no gamma; use the canonical placeholder 1")
    if args.weight_decay != 0:
        raise ValueError("Tail scale experiment requires weight_decay=0")
    if args.tail_scale_public_probe and (args.max_steps != 1 or args.tail_mechanism_non_private):
        raise ValueError("Public displacement probe is one step with the formal noise")
    if enabled(args.tail_mechanism_public_update_path) or enabled(args.tail_mechanism_public_probe_path):
        raise ValueError("Do not mix experiment-3 raw diagnostic capture with experiment 4")


def cpu_copy(p):
    return p.detach().to(device="cpu", copy=True).contiguous()


def digest(p):
    return hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def write_csv(path, rows):
    with Path(path).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def squared_cpu(tensor):
    flat = tensor.reshape(-1)
    return sum(float(c.double().square().sum()) for c in flat.split(1_000_000))


class TailScaleAudit:
    def __init__(self, records, gamma, result_dir, public, mode):
        self.path = Path(result_dir)
        self.path.mkdir(parents=True, exist_ok=True)
        self.records = records
        self.public = bool(public)
        self.gamma, self.mode = float(gamma), mode
        self.by_id = {id(r["parameter"]): r for r in records}
        if len(self.by_id) != len(records):
            raise RuntimeError("Duplicate canonical parameter in scale audit")
        tail = [r for r in records if r["category"] == "large_tail"]
        if len(tail) != 3:
            raise RuntimeError("Expected exactly three canonical tail parameters")
        self.initial = {}
        self.frozen = {}
        self.public_rows = []
        rows = []
        for r in records:
            p = r["parameter"]
            is_tail = r["category"] == "large_tail"
            p._s4_update_multiplier = self.gamma if is_tail else 1.0
            if is_tail:
                self.initial[id(p)] = cpu_copy(p)
            if r["update_role"] == "frozen":
                self.frozen[id(p)] = digest(p)
            rows.append({
                "parameter_name": r["parameter_name"], "category": r["category"],
                "update_role": r["update_role"],
                "update_multiplier": p._s4_update_multiplier,
                "effective_multiplier": 0.0 if r["update_role"] == "frozen" else p._s4_update_multiplier,
            })
        write_csv(self.path / "tail_scale_manifest.csv", rows)

    def before_update(self, p):
        return cpu_copy(p) if self.public else None

    def after_update(self, p, before, direction, step_size, grad, state):
        if not self.public:
            raise RuntimeError("Detailed step diagnostics are public-only")
        r = self.by_id[id(p)]
        after = cpu_copy(p)
        actual = after - before
        proposal = cpu_copy(direction) * (-float(step_size))
        if not torch.isfinite(actual).all() or not torch.isfinite(proposal).all():
            raise RuntimeError("Nonfinite actual/proposed update")
        error = float((actual - proposal).abs().max())
        if not torch.allclose(actual, proposal, atol=1e-6, rtol=1e-5):
            raise RuntimeError(f"Actual update mismatch: {r['parameter_name']}: {error}")
        sq = squared_cpu(actual)
        self.public_rows.append({
            "parameter_name": r["parameter_name"], "category": r["category"],
            "numel": p.numel(), "gamma": p._s4_update_multiplier,
            "actual_delta_l2": math.sqrt(sq), "actual_delta_rms": math.sqrt(sq / p.numel()),
            "relative_delta_l2": math.sqrt(sq) / (math.sqrt(squared_cpu(before)) + 1e-12),
            "proposal_l2": math.sqrt(squared_cpu(proposal)), "max_abs_proposal_error": error,
            "actual_delta_sha256": digest(actual),
            "preadam_input_sha256": digest(grad),
            "adam_m_sha256": digest(state["exp_avg"]), "adam_v_sha256": digest(state["exp_avg_sq"]),
            "public_data_only": True,
        })

    def finalize(self, optimizer, steps):
        rows = []
        for r in self.records:
            p = r["parameter"]
            if not bool(torch.isfinite(p).all()):
                raise RuntimeError(f"Nonfinite final parameter: {r['parameter_name']}")
            if id(p) in self.frozen and digest(p) != self.frozen[id(p)]:
                raise RuntimeError(f"Frozen parameter changed: {r['parameter_name']}")
            if id(p) not in self.initial:
                continue
            before = self.initial[id(p)]
            after = cpu_copy(p)
            if not torch.isfinite(after).all():
                raise RuntimeError("Nonfinite tail parameter at end of training")
            delta_sq, before_sq = squared_cpu(after - before), squared_cpu(before)
            rows.append({
                "parameter_name": r["parameter_name"], "numel": p.numel(),
                "actual_delta_l2": math.sqrt(delta_sq),
                "actual_delta_rms": math.sqrt(delta_sq / p.numel()),
                "relative_delta_l2": math.sqrt(delta_sq) / (math.sqrt(before_sq) + 1e-12),
                "initial_sha256": digest(before), "final_sha256": digest(after),
                "scope": "actual final parameter minus initialization; CPU; outside trainer timer",
            })
        write_csv(self.path / "actual_tail_displacement.csv", rows)
        if self.public:
            write_csv(self.path / "public_actual_updates.csv", self.public_rows)
        divisor = optimizer.s4_actual_divisor
        report = {
            "status": "pass", "mode": self.mode, "gamma": self.gamma, "steps": steps,
            "public_probe": self.public, "frozen_tensors_verified_at_end": len(self.frozen),
            "actual_divisor": divisor, "expected_batch_size": optimizer.expected_batch_size,
            "noise_multiplier": optimizer.noise_multiplier, "clip": optimizer.max_grad_norm,
            "pre_adam_coordinate_noise_std": optimizer.noise_multiplier * optimizer.max_grad_norm / divisor,
            "non_private_no_clipping_verified": bool(optimizer.s3e3_non_private),
            "unclipped_microbatches_verified": getattr(optimizer, "s4_unclipped_microbatches", 0),
            "tail_actual_delta_rms": math.sqrt(
                sum(r["actual_delta_l2"] ** 2 for r in rows) / sum(r["numel"] for r in rows)),
        }
        (self.path / "tail_scale_audit.json").write_text(json.dumps(report, indent=2) + "\n")
