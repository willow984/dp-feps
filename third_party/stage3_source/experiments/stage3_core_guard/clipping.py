"""Per-record signal maps. Noise calibration remains global sigma*C."""
import math
import torch
from opacus.optimizers.optimizer import _check_processed_flag, _mark_as_processed


def clip_factor(norm, bound):
    # Unlike norm+eps, maximum implements the exact piecewise definition.
    if bound == 0:
        return torch.where(norm == 0, torch.ones_like(norm), torch.zeros_like(norm))
    return bound / norm.clamp_min(bound)


def coefficients(u, v, *, policy="flat", beta=.9, scale=1., bound=.5):
    if policy not in {"flat", "core_guard", "groupwise", "static_tail", "flat_legacy"}:
        raise ValueError(f"Unknown clip policy: {policy}")
    if not (math.isfinite(bound) and bound > 0 and 0 < beta < 1 and 0 <= scale <= 1):
        raise ValueError("Invalid bound, beta or scale")
    if u.shape != v.shape or not torch.all(torch.isfinite(u) & torch.isfinite(v) & (u >= 0) & (v >= 0)):
        raise ValueError("Nonfinite/negative or mismatched norms")
    a0 = clip_factor(u, bound)
    s = torch.ones_like(u)
    if policy == "core_guard":
        cap = math.sqrt(beta ** -2 - 1) * u
        positive = v > 0
        s[positive] = (cap[positive] / v[positive]).clamp(max=1.)
    elif policy == "static_tail":
        s.fill_(scale)
    if policy == "groupwise":
        a = clip_factor(u, beta * bound)
        b = clip_factor(v, math.sqrt(1 - beta ** 2) * bound)
    else:
        norm = torch.hypot(u, s * v)
        a = (bound / (norm + 1e-6)).clamp(max=1.) if policy == "flat_legacy" else clip_factor(norm, bound)
        b = a * s
    return dict(core=a, tail=b, pre_tail_scale=s, rho=a / a0,
                clipped_norm=torch.hypot(a*u, b*v))


def norms(optimizer):
    parameters = optimizer.params
    if len({id(p) for p in parameters}) != len(parameters):
        raise RuntimeError("Duplicate canonical parameter")
    first = optimizer._get_flat_grad_sample(parameters[0])
    u = first.new_zeros(len(first), dtype=torch.float32)
    v = torch.zeros_like(u)
    for p in parameters:
        role = optimizer._s3e3_parameter_role(p)
        if role not in {"core", "exact", "projected"}:
            raise RuntimeError(f"Unsupported experiment-6 role: {role}")
        g = optimizer._get_flat_grad_sample(p)
        if len(g) != len(first):
            raise RuntimeError("Different per-record batch dimensions")
        # hypot avoids overflowing squares of already computed norms.
        n = g.flatten(1).float().norm(dim=1)
        if role == "core":
            u = torch.hypot(u, n)
        else:
            v = torch.hypot(v, n)
    return u, v


def accumulate(optimizer):
    u, v = norms(optimizer)
    c = coefficients(u, v, **optimizer.s6_config)
    if not torch.all(c["clipped_norm"] <= optimizer.max_grad_norm * (1+1e-5)):
        raise RuntimeError("Experiment-6 joint clipping bound failed")
    if optimizer.s6_config["policy"] in {"core_guard", "groupwise"}:
        if not torch.all(c["rho"] >= optimizer.s6_config["beta"] - 1e-5):
            raise RuntimeError("Experiment-6 core retention bound failed")
    roles = {}
    for p in optimizer.params:
        _check_processed_flag(p.grad_sample)
        role = optimizer._s3e3_parameter_role(p)
        roles[role] = roles.get(role, 0) + 1
        f = c["core"] if role == "core" else c["tail"]
        g = optimizer._get_flat_grad_sample(p)
        aggregate = torch.einsum("i,i...->...", f.to(g.dtype), g)
        if p.summed_grad is None:
            p.summed_grad = aggregate
        else:
            p.summed_grad.add_(aggregate)
        _mark_as_processed(p.grad_sample)
    optimizer.last_s3e3_role_counts = roles
    optimizer.s6_clip_calls += 1
    # No private per-record norms/factors retained, even for later logging.
