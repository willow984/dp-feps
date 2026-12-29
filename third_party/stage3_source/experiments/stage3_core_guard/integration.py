"""Explicit Trainer integration and isolated PUBLIC-only gradient probes."""
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from .clipping import coefficients, norms


def enabled(args):
    return getattr(args, "s6_clip_policy", "disabled") != "disabled"


def attach(args, optimizer):
    if not enabled(args):
        return
    if (args.tail_step_control != "legacy" or args.tail_update_multiplier != 1
            or args.private_carrier_mode not in {"tail_freeze", "tail_exact", "tail_projected"}
            or args.tail_mechanism_non_private or not args.dpgrape):
        raise ValueError("Experiment 6 requires unscaled formal tail routes")
    if args.tail_mechanism_public_probe_path not in (None, "", "disabled"):
        raise ValueError("Legacy private-gradient diagnostic cannot be mixed with experiment 6")
    if args.s6_clip_policy != "flat" and args.private_carrier_mode != "tail_projected":
        raise ValueError("Non-flat experiment-6 policies require projected tail")
    config = dict(policy=args.s6_clip_policy, beta=args.core_keep_ratio,
                  scale=args.tail_static_scale, bound=float(optimizer.max_grad_norm))
    coefficients(torch.zeros(1), torch.zeros(1), **config)
    optimizer.s6_config, optimizer.s6_clip_calls = config, 0
    print("EXPERIMENT6_CLIP_CONFIG " + json.dumps(config), flush=True)


def _rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()


def _restore_rng(state):
    random.setstate(state[0]); np.random.set_state(state[1])
    torch.set_rng_state(state[2]); torch.cuda.set_rng_state_all(state[3])


def save_snapshot(trainer, model, optimizer, step):
    wanted = {int(s) for s in trainer.args.s6_snapshot_steps.split(",") if s.isdigit()}
    if step not in wanted:
        return
    root = Path(trainer.args.tail_scale_result_dir)
    state = _rng()
    start = time.monotonic()
    base = getattr(model, "_module", model)
    path = root / f"public_probe_model_step_{step}.pt"
    payload = {k: v.detach().cpu() for k, v in base.state_dict().items()}
    torch.save(payload, path)
    _restore_rng(state)
    with (root / "snapshot_events.jsonl").open("a") as out:
        out.write(json.dumps(dict(step=step, seconds=time.monotonic()-start, path=str(path),
                                  noise_calls=optimizer.noise_injection_count, rng_restored=True)) + "\n")
    print(f"EXPERIMENT6_SNAPSHOT step={step} path={path}", flush=True)


def probe(trainer, model, optimizer):
    """No optimizer step, no noise, public dev only, same checkpoint for all maps."""
    if trainer.eval_dataset is None or len(trainer.eval_dataset) < 64:
        raise RuntimeError("Public dev dataset missing")
    if optimizer.privacy_microbatch_index or optimizer.noise_injection_count:
        raise RuntimeError("Public probes must use an isolated fresh process")
    state, training = _rng(), model.training
    before = {k: p._version for k, p in model.named_parameters()}
    chunks = []
    start = time.monotonic()
    try:
        loader = DataLoader(Subset(trainer.eval_dataset, range(64)), batch_size=4,
                            shuffle=False, collate_fn=trainer.data_collator)
        model.train()
        for inputs in loader:
            optimizer.zero_grad()
            with trainer.compute_loss_context_manager():
                loss = trainer.compute_loss(model, trainer._prepare_inputs(inputs))
            loss.backward()
            u, v = norms(optimizer)
            chunks.append((u.detach().cpu(), v.detach().cpu()))
            optimizer.zero_grad()
    finally:
        optimizer.zero_grad()
        model.train(training)
        _restore_rng(state)
    if before != {k: p._version for k, p in model.named_parameters()}:
        raise RuntimeError("Public gradient probe changed parameters")
    if optimizer.noise_injection_count or optimizer.privacy_microbatch_index or optimizer.s6_clip_calls:
        raise RuntimeError("Public probe unexpectedly invoked training")
    u, v = (torch.cat([p[i] for p in chunks]) for i in (0, 1))
    def stats(x):
        q = torch.quantile(x.double(), torch.tensor([.1, .5, .9], dtype=torch.double))
        return dict(p10=q[0].item(), median=q[1].item(), p90=q[2].item(), mean=x.double().mean().item())
    maps = {"P": ("flat", .9), "C70": ("core_guard", .7),
            "C90": ("core_guard", .9), "G90": ("groupwise", .9), "S90": ("static_tail", .9)}
    rows = {}
    for name, (policy, beta) in maps.items():
        c = coefficients(u, v, policy=policy, beta=beta, scale=trainer.args.tail_static_scale)
        rows[name] = dict(rho=stats(c["rho"]), tail_signal_factor=stats(c["tail"]),
                          pre_tail_scale=stats(c["pre_tail_scale"]),
                          cap_fraction=float((c["pre_tail_scale"] < 1).float().mean()),
                          max_clipped_norm=float(c["clipped_norm"].max()))
    c90 = coefficients(u, v, policy="core_guard")
    payload = dict(status="pass", public_data_only=True, samples=64,
                   model_updates=0, noise_calls=0, accountant_events=0,
                   parameters_unchanged=True, rng_restored=True, seconds=time.monotonic()-start,
                   route=trainer.args.private_carrier_mode,
                   checkpoint=trainer.args.s6_probe_checkpoint,
                   core_norm=stats(u), tail_norm=stats(v), policies=rows,
                   public_c90_scales=c90["pre_tail_scale"].tolist())
    path = Path(trainer.args.tail_scale_result_dir) / "public_geometry.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print("EXPERIMENT6_PUBLIC_PROBE_PASS " + str(path), flush=True)


def finalize(args, optimizer, step):
    if not enabled(args):
        return
    if optimizer.s6_clip_calls != step * 16:
        raise RuntimeError("Experiment-6 clipping call count mismatch")
    if optimizer._diagnostic_norm_chunks or optimizer._diagnostic_clip_factor_chunks or optimizer._pending_mechanism_diagnostics:
        raise RuntimeError("Private gradient diagnostic cache was retained")
    payload = dict(status="pass", config=optimizer.s6_config, steps=step,
                   clip_calls=optimizer.s6_clip_calls, private_norm_cache_disabled=True,
                   actual_divisor=optimizer.s4_actual_divisor,
                   noise_multiplier=optimizer.noise_multiplier, noise_calls=optimizer.noise_injection_count)
    (Path(args.tail_scale_result_dir)/"core_guard_audit.json").write_text(json.dumps(payload, indent=2)+"\n")
