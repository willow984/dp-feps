"""Public-only configuration and accountant regression; never loads formal data."""
import json
from pathlib import Path
from opacus.accountants import RDPAccountant, PRVAccountant
from settings import ROOT, read_json, sha
from full_spec import METHODS, SEEDS, config, N, Q, STEPS, DELTA, SIGMA


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


source = read_json(ROOT / 'records/accounting_G9_SST2_eps3.json')
assert (source['N'], source['q'], source['logical_updates'], source['delta'], source['sigma']) == (N, Q, STEPS, DELTA, SIGMA)
rdp, prv = RDPAccountant(), PRVAccountant()
rdp.history = [(SIGMA, Q, STEPS)]
prv.history = [(SIGMA, Q, STEPS)]
epsilon, order = rdp.get_privacy_spent(delta=DELTA)
cross = prv.get_epsilon(delta=DELTA)
if epsilon > 3 or cross > epsilon or abs(epsilon - source['epsilon_upper']) > 1e-10:
    raise RuntimeError('G9 accountant regression failed')
write_new(ROOT / 'checks/accounting.json', dict(status='passed', N=N, q=Q, steps=STEPS,
    delta=DELTA, sigma=SIGMA, divisor=1024, epsilon_rdp=epsilon, epsilon_prv=cross,
    optimal_order=float(order), sigma_search=False, original_receipt_sha256=sha(ROOT / 'records/accounting_G9_SST2_eps3.json')))
sets = {}
for split, count in (('public_basis', 64), ('public_train', 1024), ('public_select', 256)):
    rows = read_json(ROOT / f'data/SST2/roberta-base/{split}.json')
    ids = {row['id'] for row in rows}
    assert len(rows) == len(ids) == count
    for previous in sets.values():
        assert not ids.intersection(previous)
    sets[split] = ids
write_new(ROOT / 'checks/public_data.json', dict(status='passed', counts={k: len(v) for k, v in sets.items()},
                                               id_disjoint=True, private_files_opened=0))
jobs = []
for seed in SEEDS:
    for method in METHODS:
        row = config(method, seed)
        relative = f'configs/jobs/{row["run_id"]}.json'
        write_new(ROOT / relative, row)
        jobs.append(dict(run_id=row['run_id'], method=method, seed=seed, config=relative))
write_new(ROOT / 'configs/jobs.json', jobs)
print(json.dumps(dict(status='passed', jobs=len(jobs), epsilon_rdp=epsilon, epsilon_prv=cross, sigma=SIGMA)))

