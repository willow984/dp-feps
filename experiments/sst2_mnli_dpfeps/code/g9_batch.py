"""G9 (notes/G9_完整训练集上的H32_SST2先行_20261115.md, sections 4 and 5; rules written 2026-11-15 before any result).
  python g9_batch.py make <task> [smoke]   -> configs/g9_<task>[_smoke]/ + jobs file
  python g9_batch.py analyze <task>        -> reports/G9_<task>.json
Arms F (lr1 core, frozen vocabulary) and H32 (same core + 32 shared coefficients, locked public directions); epsilon 3 and 8;
core LR 5e-4, 1e-3, 2e-3; H32 tail LR = core LR x (current-scheme tail LR / current-scheme core LR); seeds 13, 42, 2026, 7, 1234.
Selection per arm and epsilon: calibrated CE on public_select + explore_dev pooled (2,256 records), mean over seeds; within 0.005 the
higher pooled accuracy, then the smaller LR. Reported: GLUE validation accuracy at the selected LR; H32 - F paired by seed.
"""
import json, math, sys
import numpy as np
from settings import ROOT, read_json
from phase24_analysis import fit_temperature, scores

RUNS = ROOT / 'results/runs'; SEEDS = (13, 42, 2026, 7, 1234); LRS = (5e-4, 1e-3, 2e-3); EPS = (3, 8)
BASE = {'SST2': dict(F='configs/templates/SST2_F_lr1_p1.json', H32='configs/g7l_p1/G7L_SST2_H32_R42.json')}; LI = {'SST2': {3: 91.86, 8: 92.09}}; FLOOR = {'SST2': 89.0}


def make(task, smoke):
    name = f'g9_{task}' + ('_smoke' if smoke else ''); out = ROOT / 'configs' / name; out.mkdir(parents=True, exist_ok=False); jobs = []
    h = read_json(ROOT / BASE[task]['H32']); ratio = h['tail_learning_rate'] / h['learning_rate']
    for eps in EPS:
        rec = f'records/accounting_G9_{task}_eps{eps}.json'; acc = read_json(ROOT / rec)
        for arm in ('F', 'H32'):
            for lr in (LRS[1:2] if smoke else LRS):
                for s in (SEEDS[:1] if smoke else SEEDS):
                    rid = ('SMOKE_' if smoke else '') + f'G9_{task}_{arm}_eps{eps}_lr{lr:g}_R{s}'; r = read_json(ROOT / BASE[task][arm])
                    r.update(run_id=rid, stage='G9_full', unit='G9', phase='G9', scope='g9_full_private', purpose='test' if smoke else 'matrix', seed=s, projector_seed=13, train_split='private_full',
                             public_data_only=False, N=acc['N'], q=acc['q'], divisor=256,   # the engine declares fixed divisors 64 and 256 only; Adam is invariant to this scale (its epsilon is 1e-8), the expected batch is 1024
                              sigma=acc['sigma'], delta=acc['delta'], epsilon_upper=acc['epsilon_upper'], epsilon_target=eps,
                             accounting_receipt_path=rec, steps=3 if smoke else acc['logical_updates'], planned_horizon=acc['logical_updates'], learning_rate=lr,
                             tail_learning_rate=lr * ratio if arm == 'H32' else None, evaluation_steps=[3 if smoke else acc['logical_updates']],
                             evaluation_splits=['public_select', 'explore_dev', 'glue_dev'], est_mem_gb=8, logical_arm=arm, actual_variant=f'{arm}_eps{eps}_lr{lr:g}')
                    assert r['method'] == arm and r['core_extra'] == 'lr1' and r['C'] == .5
                    (out / f'{rid}.json').write_text(json.dumps(r, indent=1)); jobs.append(rid)
    jobs.sort(key=lambda x: SEEDS.index(int(x.rsplit('_R', 1)[1])))
    (ROOT / f'configs/{name}_jobs.json').write_text(json.dumps(jobs, indent=1)); print(len(jobs), 'jobs')


def load(rid, split):
    step = read_json(RUNS / rid / 'config.json')['steps']; return [json.loads(l) for l in open(RUNS / rid / f'evaluation_{step:04d}_{split}.jsonl')]


def paired(a, b):
    d = np.array(a) - np.array(b); return dict(diff=float(d.mean()), se=float(d.std(ddof=1) / math.sqrt(len(d))), per_seed=[float(x) for x in d])


def analyze(task):
    out = dict(task=task, li_2022=LI[task], cells={})
    for eps in EPS:
        cell = {}
        for arm in ('F', 'H32'):
            tab = []
            for i, lr in enumerate(LRS):
                ids = [f'G9_{task}_{arm}_eps{eps}_lr{lr:g}_R{s}' for s in SEEDS]
                if any(read_json(RUNS / r / 'metadata.json')['status'] != 'complete' for r in ids):
                    tab.append(dict(lr=lr, order=i, failed=True)); continue
                pool = [scores(rows, fit_temperature(rows)) for rows in (load(r, 'public_select') + load(r, 'explore_dev') for r in ids)]
                dev = [100 * float(np.mean([x['prediction'] == x['label'] for x in load(r, 'glue_dev')])) for r in ids]
                tab.append(dict(lr=lr, order=i, sel_cce=float(np.mean([p['calibrated_ce'] for p in pool])), sel_acc=100 * float(np.mean([p['accuracy'] for p in pool])), glue_dev=dev,
                                glue_dev_mean=float(np.mean(dev)), glue_dev_se=float(np.std(dev, ddof=1) / math.sqrt(len(dev)))))
            ok = [t for t in tab if 'failed' not in t]; best = min(t['sel_cce'] for t in ok); ch = sorted([t for t in ok if t['sel_cce'] - best < .005], key=lambda t: (-t['sel_acc'], t['order']))[0]
            cell[arm] = dict(chosen_lr=ch['lr'], edge=ch['order'] in (0, len(tab) - 1), glue_dev=ch['glue_dev'], mean=ch['glue_dev_mean'], se=ch['glue_dev_se'], table=tab)
        d = paired(cell['H32']['glue_dev'], cell['F']['glue_dev'])
        cell['H32_minus_F'] = d; cell['verdict'] = ('gain' if d['diff'] >= .3 and d['diff'] >= 2 * d['se'] else 'none' if abs(d['diff']) < .3 else 'loss' if d['diff'] <= -.3 and -d['diff'] >= 2 * d['se'] else 'undetermined')
        cell['per_lr_H32_minus_F'] = {f'{lr:g}': paired(a['glue_dev'], b['glue_dev']) for lr, a, b in zip(LRS, cell['H32']['table'], cell['F']['table']) if 'failed' not in a and 'failed' not in b}
        cell['vs_li'] = {arm: cell[arm]['mean'] - LI[task][eps] for arm in ('F', 'H32')}; out['cells'][str(eps)] = cell
    out['implementation_check'] = bool(out['cells']['8']['F']['mean'] >= FLOOR[task])
    (ROOT / f'reports/G9_{task}.json').open('x').write(json.dumps(out, indent=1)); f = lambda p: f"{p['diff']:+.2f} ({p['se']:.2f})"
    for eps, c in out['cells'].items():
        print(f'eps {eps}: Li {LI[task][int(eps)]}')
        for arm in ('F', 'H32'):
            print(f'  {arm:4s} chosen lr {c[arm]["chosen_lr"]:g} edge {c[arm]["edge"]} glue_dev {c[arm]["mean"]:.2f} ({c[arm]["se"]:.2f})', [(t['lr'], 'failed') if 'failed' in t else (t['lr'], round(t['sel_cce'], 4), round(t['sel_acc'], 2), round(t['glue_dev_mean'], 2)) for t in c[arm]['table']])
        print('  H32 - F', f(c['H32_minus_F']), c['verdict'], '| per lr', {k: f(v) for k, v in c['per_lr_H32_minus_F'].items()}, '| vs Li', {k: round(v, 2) for k, v in c['vs_li'].items()})
    print('implementation check (F at eps 8 >=', FLOOR[task], '):', out['implementation_check'])


if __name__ == '__main__':
    make(sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == 'smoke') if sys.argv[1] == 'make' else analyze(sys.argv[2])
