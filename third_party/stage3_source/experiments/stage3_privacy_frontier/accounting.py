"""Two separately implemented Poisson RDP accountants, fixed public plan."""
import json
import importlib.metadata
from pathlib import Path

from opacus.accountants.analysis import rdp
from dp_accounting import dp_event, privacy_accountant
from dp_accounting.rdp import rdp_privacy_accountant

Q, DELTA, STEPS, DIVISOR, CLIP = .0625, 1e-5, 200, 64, .5
# Integer orders avoid the different fractional-series convergence heuristics
# of Opacus 1.4 and dp-accounting 0.6. This is a conservative valid RDP grid.
ORDERS = list(range(2, 65)) + [80, 96, 128, 192, 256]


def epsilon(sigma, steps=STEPS):
    values = rdp.compute_rdp(q=Q, noise_multiplier=sigma, steps=steps, orders=ORDERS)
    return float(rdp.get_privacy_spent(orders=ORDERS, rdp=values, delta=DELTA)[0])


def reference_epsilon(sigma, steps=STEPS):
    acc = rdp_privacy_accountant.RdpAccountant(
        orders=ORDERS, neighboring_relation=privacy_accountant.NeighboringRelation.ADD_OR_REMOVE_ONE)
    acc.compose(dp_event.PoissonSampledDpEvent(Q, dp_event.GaussianDpEvent(sigma)), count=steps)
    return float(acc.get_epsilon(DELTA))


def solve(target):
    lo, hi = .25, 2.
    while epsilon(hi) > target:
        hi *= 2
    for _ in range(35):
        mid = (lo + hi) / 2
        if epsilon(mid) > target - 1e-6:
            lo = mid
        else:
            hi = mid
    actual, reference = epsilon(hi), reference_epsilon(hi)
    if not (actual <= target and reference <= target and
            abs(actual-reference) < 1e-5 and target-actual <= max(.01, target*.01)):
        raise RuntimeError("Independent privacy accounting validation failed")
    return dict(target_epsilon=target, sigma=hi, actual_epsilon=actual,
                reference_epsilon=reference)


def plan():
    return dict(q=Q, delta=DELTA, steps=STEPS, divisor=DIVISOR, clip=CLIP,
                adjacency="add_remove_fixed_public_slots", orders=ORDERS,
                versions={n: importlib.metadata.version(n) for n in ("opacus", "dp-accounting", "torch")},
                sigma_search_tolerance=1e-6, cross_check_tolerance=1e-5,
                targets={str(e): solve(e) for e in (1, 3, 6)})


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("output", type=Path)
    a = p.parse_args(); a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(plan(), indent=2)+"\n")
    print("ACCOUNTANT_PLAN_VERIFIED", a.output)
