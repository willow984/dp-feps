"""Claude 2026-11-17: configurations and summary for the full-MNLI plugin comparison (EXPERIMENT.md).
  python mnli_plugins.py make <stage>   -> configs/<stage>/*.json + configs/<stage>_jobs.json   (stage lists in STAGES)
  python mnli_plugins.py analyze        -> prints every completed cell and the paired H32 - original differences"""
import json, math, sys
import numpy as np
from settings import ROOT, read_json
from full_spec import TASKS

SEEDS = (13, 42, 2026, 7, 1234)
STAGES = {'lora_r1': [('L-F', s, 18, 5e-4, None) for s in SEEDS] + [('L-H32', s, 18, 5e-4, 6.3e-4) for s in SEEDS]}   # EXPERIMENT.md section 2
STAGES['grape_r1'] = [('G-Ew', s, 18, 3e-4, None) for s in SEEDS] + [('G-H32', s, 18, 3e-4, 6.3e-4) for s in SEEDS]   # EXPERIMENT.md section 6
NEW_SEEDS = (42, 2026, 7, 1234)
STAGES['lora_lr'] = ([('L-H32', s, 18, 5e-4, 2e-3) for s in NEW_SEEDS] + [('L-F', s, 18, 1e-3, None) for s in SEEDS] + [('L-H32', s, 18, 1e-3, 6.3e-4) for s in SEEDS]
                     + [('L-H32', s, 18, 1e-3, 2e-3) for s in SEEDS])   # EXPERIMENT.md section 8
STAGES['lora_screen'] = [('L-H32', 13, 18, 5e-4, 2e-3), ('L-H32', 13, 18, 5e-4, 2e-4)]   # EXPERIMENT.md section 6
STAGES['t1_eps8'] = [('G-Ew', s, 18, 3e-4, None, 8) for s in SEEDS[:3]] + [('L-F', s, 18, 5e-4, None, 8) for s in SEEDS]   # 2026-11-18 Table 1 on full data (G9 doc section 15)
STAGES['t1b'] = [('G-Ew', 7, 18, 3e-4, None, 8)]   # 2026-11-18 night: Table 1, DP-GRAPE eps 8 fourth seed (G9 doc section 16)
STAGES['t1c'] = [('G-Ew', 1234, 18, 3e-4, None, 8), ('G-Ew', 13, 18, 3e-4, None, 1)]   # 2026-11-19: Table 1, DP-GRAPE eps 8 fifth seed and eps 1 first seed (G9 doc section 17)
STAGES['t1d'] = [('L-F', s, 18, 5e-4, None, 1) for s in (13, 42, 2026)]   # 2026-11-19: Table 1, DP-LoRA eps 1 (G9 doc section 18)
STAGES['t1e'] = [('G-Ew', s, 18, 3e-4, None, 1) for s in (42, 2026, 7, 1234)] + [('L-F', s, 18, 5e-4, None, 1) for s in (7, 1234)]   # 2026-11-19 day: Table 1 eps 1 (G9 doc section 19)


def row(method, seed, epochs, lr, tlr, eps=3, run_id=None, authorization=None):
    acc_path = f'records/accounting_MNLI_E{epochs}_eps{eps:g}.json'; acc = read_json(ROOT / acc_path); t = TASKS['MNLI']; T = acc['logical_updates']
    return dict(run_id=run_id or f'MNLIFULL_{method.replace("-", "_")}_E{epochs}_eps{eps:g}_lr{lr:g}' + (f'_tlr{tlr:g}' if tlr else '') + f'_R{seed}',
                method=method, seed=seed, unit=t['unit'], task='MNLI', model_name='roberta-base', N=acc['N'], q=acc['q'], divisor=acc['divisor'], steps=T,
                C=t['C'], sigma=acc['sigma'], delta=acc['delta'], learning_rate=lr, tail_learning_rate=tlr, tail_scale=t['scale'], geometry_dir=t['geometry'],
                schedule='constant', candidate='fixed', core_candidate='fixed', tail_candidate='fixed', batch_token_budget=6000, batch_cap=64,
                public_evaluation_steps=[T // 3, 2 * T // 3], accounting=acc_path, authorization=authorization, epochs=epochs, epsilon_target=eps)


def make(stage):
    out = ROOT / 'configs' / stage; out.mkdir(parents=True, exist_ok=False); jobs = []
    for spec in STAGES[stage]:
        r = row(*spec, authorization=f'records/authorization_{stage}.json'); (out / f'{r["run_id"]}.json').write_text(json.dumps(r, indent=1)); jobs.append(r['run_id'])
    (ROOT / f'configs/{stage}_jobs.json').write_text(json.dumps(jobs, indent=1)); print(len(jobs), 'jobs')


def acc(path):
    rows = [json.loads(l) for l in open(path)]; return 100 * float(np.mean([int(np.argmax(r['label_logits'])) == r['label'] for r in rows])), float(np.mean([r['loss'] for r in rows]))


def analyze():
    cells = {}
    for d in sorted((ROOT / 'results/runs').glob('MNLIFULL_*')):
        m = read_json(d / 'metadata.json')
        if m['status'] != 'complete':
            print('NOT COMPLETE', d.name, m['status']); continue
        c = read_json(d / 'config.json'); dev = acc(d / 'final_evaluation.jsonl'); sel = [acc(d / f'final_{s}.jsonl') for s in ('public_select', 'explore_dev')]
        cells.setdefault((c['method'], c['epochs'], c['epsilon_target'], c['learning_rate'], c['tail_learning_rate']), {})[c['seed']] = dict(dev=dev[0], sel_loss=(sel[0][1] * 384 + sel[1][1] * 2000) / 2384)
    for k, v in sorted(cells.items(), key=lambda x: str(x[0])):
        d = [x['dev'] for x in v.values()]
        print(k, 'seeds', list(v), 'dev', [round(x, 2) for x in d], 'mean %.2f' % np.mean(d) + (' (SE %.2f)' % (np.std(d, ddof=1) / math.sqrt(len(d))) if len(d) > 1 else ''), '| public loss %.4f' % np.mean([x['sel_loss'] for x in v.values()]))
    for (m, e, eps, lr, tlr), v in cells.items():
        if m.endswith('H32'):
            for (m2, e2, eps2, lr2, t2), f in cells.items():
                if m2 == m.replace('H32', 'F' if m.startswith('L') else 'Ew') and (e2, eps2, lr2) == (e, eps, lr):
                    s = [x for x in v if x in f]; d = np.array([v[x]['dev'] - f[x]['dev'] for x in s])
                    print(f'{m} - {m2}  E{e} eps{eps} lr {lr:g} tail {tlr:g}: {d.mean():+.2f}' + (f' (SE {d.std(ddof=1) / math.sqrt(len(d)):.2f})' if len(d) > 1 else ''), 'seeds', s, d.round(2))


if __name__ == '__main__':
    make(sys.argv[2]) if sys.argv[1] == 'make' else analyze()
