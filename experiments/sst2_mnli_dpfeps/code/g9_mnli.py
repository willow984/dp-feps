"""G9 on the full MNLI training set (design doc section 14; rules written 2026-11-16 before any result).
  python g9_mnli.py make <stage>   -> configs/g9_MNLI_<stage>/ + jobs file + records/authorization_20261116_G9_MNLI_<stage>.json is written separately
  python g9_mnli.py analyze        -> prints every completed cell (no report file; reports are written per stage by hand-off scripts)
Arms F (lr1 core, frozen vocabulary) and H32 (same core + 32 shared coefficients, locked MNLI public directions and scale).
Cell = (arm, epsilon, core LR, tail LR). Stage lists are explicit below.
"""
import json, math, sys
import numpy as np
from settings import ROOT, read_json
from phase24_analysis import fit_temperature, scores

RUNS = ROOT / 'results/runs'; BASE = dict(F='configs/templates/MNLI_F_lr1_p4.json', H32='configs/g7l_p1/G7L_MNLI_H32_R42.json'); LI = {3: 82.45, 8: 83.20}
STAGES = {'smoke': [('F', 3, 1e-3, None, 13), ('H32', 3, 1e-3, 3.16227766e-3, 13)],
          's1': [('F', 3, 5e-4, None, 13), ('F', 3, 1e-3, None, 13), ('F', 3, 2e-3, None, 13), ('H32', 3, 1e-3, 1e-3, 13), ('H32', 3, 1e-3, 3.16227766e-3, 13),
                 ('F', 3, 1e-3, None, 42), ('H32', 3, 1e-3, 1e-3, 42), ('H32', 3, 1e-3, 3.16227766e-3, 42)]}
STAGES['t1'] = [('H32', 3, 1e-3, 1e-3, s) for s in (2026, 7, 1234)] + [('H32', 8, 1e-3, 1e-3, s) for s in (13, 42, 2026, 7, 1234)]   # 2026-11-18 Table 1 on full data (doc section 15)
STAGES['t1e'] = [('H32', 1, 1e-3, 1e-3, s) for s in (13, 42, 2026, 7, 1234)] + [('F', 3, 1e-3, None, s) for s in (2026, 7, 1234)]   # 2026-11-19 day: Table 1 eps 1 and the fixed-core F to 5 seeds (doc section 19)
STAGES['f8'] = [('F', 8, 1e-3, None, s) for s in (13, 42, 2026, 7, 1234)]   # 2026-11-20 night: fixed-core F at eps 8 (doc section 20.2)
STAGES['f1'] = [('F', 1, 1e-3, None, s) for s in (13, 42, 2026, 7, 1234)]   # 2026-11-20 day: fixed-core F at eps 1 (doc section 21)


def rid(arm, eps, clr, tlr, seed):
    return f'G9_MNLI_{arm}_eps{eps}_lr{clr:g}' + (f'_tlr{tlr:.3g}' if tlr else '') + f'_R{seed}'


def make(stage):
    out = ROOT / f'configs/g9_MNLI_{stage}'; out.mkdir(parents=True, exist_ok=False); jobs = []; smoke = stage == 'smoke'
    for arm, eps, clr, tlr, seed in STAGES[stage]:
        rec = f'records/accounting_G9_MNLI_eps{eps}.json'; acc = read_json(ROOT / rec); r = read_json(ROOT / BASE[arm]); name = ('SMOKE_' if smoke else '') + rid(arm, eps, clr, tlr, seed); T = acc['logical_updates']
        r.update(run_id=name, stage='G9_mnli', unit='G9', phase='G9', scope='g9_full_private', purpose='test' if smoke else 'matrix', seed=seed, projector_seed=13, train_split='private_full',
                 public_data_only=False, N=acc['N'], q=acc['q'], divisor=256,   # engine constant; Adam is invariant to this scale; the expected batch is q N = 6219
                 sigma=acc['sigma'], delta=acc['delta'], epsilon_upper=acc['epsilon_upper'], epsilon_target=eps, accounting_receipt_path=rec, steps=3 if smoke else T, planned_horizon=T,
                 learning_rate=clr, tail_learning_rate=tlr, evaluation_steps=[3 if smoke else T], public_evaluation_steps=[2] if smoke else [T // 3, 2 * T // 3],
                 evaluation_splits=['public_select', 'explore_dev', 'glue_dev'], est_mem_gb=8, logical_arm=arm, actual_variant=name, authorization=f'records/authorization_20261116_G9_MNLI_{stage}.json')
        assert r['method'] == arm and r['core_extra'] == 'lr1' and r['C'] == 10.
        (out / f'{name}.json').write_text(json.dumps(r, indent=1)); jobs.append(name)
    (ROOT / f'configs/g9_MNLI_{stage}_jobs.json').write_text(json.dumps(jobs, indent=1)); print(len(jobs), 'jobs')


def load(run, split, step):
    return [json.loads(l) for l in open(RUNS / run / f'evaluation_{step:04d}_{split}.jsonl')]


def analyze():
    cells = {}
    for d in sorted(RUNS.glob('G9_MNLI_*')):
        m = read_json(d / 'metadata.json'); c = read_json(d / 'config.json')
        if m['status'] != 'complete':
            print('NOT COMPLETE', d.name, m['status']); continue
        T = c['steps']; pool = load(d.name, 'public_select', T) + load(d.name, 'explore_dev', T); s = scores(pool, fit_temperature(pool)); dev = load(d.name, 'glue_dev', T)
        mid = [100 * float(np.mean([x['prediction'] == x['label'] for x in load(d.name, 'explore_dev', t)])) for t in c['public_evaluation_steps']]
        cells.setdefault((c['logical_arm'], c['epsilon_target'], c['learning_rate'], c['tail_learning_rate']), {})[c['seed']] = dict(dev=100 * float(np.mean([x['prediction'] == x['label'] for x in dev])), sel_cce=s['calibrated_ce'], sel_acc=100 * s['accuracy'], explore_mid=mid)
    for k, v in cells.items():
        dv = [x['dev'] for x in v.values()]
        print(k, 'seeds', list(v), 'dev', [round(x, 2) for x in dv], 'mean %.2f' % np.mean(dv), '| sel cce %.4f acc %.2f' % (np.mean([x['sel_cce'] for x in v.values()]), np.mean([x['sel_acc'] for x in v.values()])),
              '| explore_dev at 1/3, 2/3 of training', [[round(y, 1) for y in x['explore_mid']] for x in v.values()], '| vs Li %+.2f' % (np.mean(dv) - LI[k[1]]))
    for (arm, eps, clr, tlr), v in cells.items():
        if arm == 'H32' and ('F', eps, clr, None) in cells:
            f = cells[('F', eps, clr, None)]; common = [s for s in v if s in f]; d = np.array([v[s]['dev'] - f[s]['dev'] for s in common])
            print(f'H32 - F  eps {eps} core {clr:g} tail {tlr:.3g}: {d.mean():+.2f}' + (f' (SE {d.std(ddof=1) / math.sqrt(len(d)):.2f})' if len(d) > 1 else ''), 'seeds', common, d.round(2))


if __name__ == '__main__':
    make(sys.argv[2]) if sys.argv[1] == 'make' else analyze()
