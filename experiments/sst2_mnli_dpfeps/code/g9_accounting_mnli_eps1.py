"""G9 MNLI: noise multiplier for the full-data protocol (design doc section 14): Poisson sampling at the SST-2 rate q = 1024 / 64005
(expected batch q N), T = round(18 / q) steps (18 epochs), delta = 1 / (2 N), target epsilon 1 (2026-11-19 copy of g9_accounting_mnli.py for Table 1 eps 1). As g9_accounting.py: sigma = the
smallest value (bisection) whose Opacus RDP epsilon is <= the target; the PRV epsilon at that sigma is recorded as a cross-check.
  python g9_accounting_mnli.py   -> records/accounting_G9_MNLI_eps{3,8}.json"""
from opacus.accountants import RDPAccountant, PRVAccountant
from settings import ROOT, read_json, dump, sha

task = 'MNLI'; N = read_json(ROOT / f'data/g9/{task}/lock.json')['private_full']; q = 1024 / 64005; T = round(18 / q); delta = 1 / (2 * N)


def rdp(sigma):
    a = RDPAccountant(); a.history = [(float(sigma), q, T)]; return a.get_privacy_spent(delta=delta)[0]


def prv(sigma):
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
    dump(out, dict(status='passed', task=task, N=N, expected_batch=q * N, q=q, logical_updates=T, epochs=18, delta=delta, epsilon_target=target, sigma=hi, epsilon_upper=e, epsilon_prv=p,
                   accountant='opacus RDPAccountant (upper bound used); PRVAccountant as cross-check', sampling='Poisson', source_sha256={'code/g9_accounting_mnli_eps1.py': sha(ROOT / 'code/g9_accounting_mnli_eps1.py')}))
    print('SIGMA', task, target, hi, 'rdp', e, 'prv', p, 'q', q, 'T', T, 'batch', q * N, 'delta', delta, flush=True)
