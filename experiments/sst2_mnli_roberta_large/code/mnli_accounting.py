"""Noise multiplier for the full-MNLI plugin protocol (EXPERIMENT.md): Poisson q = 1024 / 64005 (the SST-2 rate, expected batch 6219),
T = round(E / q) steps for E epochs, delta = 1 / (2 N); sigma = smallest value (bisection) with Opacus RDP epsilon <= target, PRV epsilon
recorded as a cross-check.   python mnli_accounting.py <epochs> <epsilon>   -> records/accounting_MNLI_E<epochs>_eps<epsilon>.json"""
import sys
from opacus.accountants import RDPAccountant, PRVAccountant
from settings import ROOT, read_json, dump

E, target = int(sys.argv[1]), float(sys.argv[2]); N = read_json(ROOT / 'data/formal/MNLI/lock.json')['private_full']; q = 1024 / 64005; T = round(E / q); delta = 1 / (2 * N)
rdp = lambda s: (lambda a: (setattr(a, 'history', [(float(s), q, T)]), a.get_privacy_spent(delta=delta)[0])[1])(RDPAccountant())
lo, hi = .2, 20.
assert rdp(lo) > target >= rdp(hi)
for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (lo, mid) if rdp(mid) <= target else (mid, hi)
a = PRVAccountant(); a.history = [(float(hi), q, T)]; prv = a.get_epsilon(delta=delta); assert prv <= rdp(hi) + 1e-6
out = ROOT / f'records/accounting_MNLI_E{E}_eps{target:g}.json'; assert not out.exists()
dump(out, dict(task='MNLI', N=N, q=q, expected_batch=q * N, divisor=round(q * N), epochs=E, logical_updates=T, delta=delta, epsilon_target=target, sigma=hi, epsilon_upper=rdp(hi), epsilon_prv=prv))
print('SIGMA', E, target, hi, 'rdp', rdp(hi), 'prv', prv, 'T', T, 'batch', q * N, flush=True)
