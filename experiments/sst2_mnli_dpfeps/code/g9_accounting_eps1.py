"""G9: noise multiplier for the full-data protocol (design doc section 2): Poisson sampling q = 1024 / N, T = round(3 N / 1024) steps,
delta = 1 / (2 N), target epsilon 1 (2026-11-18 copy of g9_accounting.py for Table 1, eps 1). sigma = smallest value (bisection, 60 halvings) whose Opacus RDP epsilon is <= the target; the
PRV accountant's epsilon for that sigma is recorded as a cross-check (it must not exceed the RDP value).
  python g9_accounting.py <task>   -> records/accounting_G9_<task>_eps1.json"""
import sys
from opacus.accountants import RDPAccountant
from opacus.accountants.analysis import prv as prv_tools
from settings import ROOT, read_json, dump, sha

task = sys.argv[1]; N = read_json(ROOT / f'data/g9/{task}/lock.json')['private_full']; B = 1024; q = B / N; T = round(3 * N / B); delta = 1 / (2 * N)


def rdp(sigma):
    a = RDPAccountant(); a.history = [(float(sigma), q, T)]; return a.get_privacy_spent(delta=delta)[0]


def prv(sigma):
    p = prv_tools.PoissonSubsampledGaussianPRV(sample_rate=q, noise_multiplier=sigma); dom = prv_tools.Domain.create_aligned(-50, 50, 1e-3) if hasattr(prv_tools.Domain, 'create_aligned') else None
    from opacus.accountants import PRVAccountant
    a = PRVAccountant(); a.history = [(float(sigma), q, T)]; return a.get_epsilon(delta=delta)


for target in (1,):
    lo, hi = .2, 20.
    assert rdp(lo) > target >= rdp(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        if rdp(mid) <= target:
            hi = mid
        else:
            lo = mid
    e = rdp(hi); p = prv(hi); assert e <= target and p <= e + 1e-6
    out = ROOT / f'records/accounting_G9_{task}_eps{target}.json'; assert not out.exists()
    dump(out, dict(status='passed', task=task, N=N, expected_batch=B, q=q, logical_updates=T, divisor=B, delta=delta, epsilon_target=target, sigma=hi, epsilon_upper=e, epsilon_prv=p,
                   accountant='opacus RDPAccountant (upper bound used); PRVAccountant as cross-check', sampling='Poisson', source_sha256={'code/g9_accounting_eps1.py': sha(ROOT / 'code/g9_accounting_eps1.py')}))
    print('SIGMA', task, target, hi, 'rdp', e, 'prv', p, 'q', q, 'T', T, 'delta', delta, flush=True)
