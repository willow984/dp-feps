"""G9 learning-rate supplement (design doc section 12): the analysis of g9_batch.py with core LR 4e-3 added to the grid.
  python g9_supp.py SST2   -> reports/G9_SST2_supp.json"""
import sys
import g9_batch
g9_batch.LRS = (5e-4, 1e-3, 2e-3, 4e-3)


def analyze(task):
    import json, math
    import numpy as np
    from g9_batch import ROOT, RUNS, SEEDS, LRS, EPS, LI, load, paired, read_json, fit_temperature, scores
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
                tab.append(dict(lr=lr, order=i, sel_cce=float(np.mean([p['calibrated_ce'] for p in pool])), sel_acc=100 * float(np.mean([p['accuracy'] for p in pool])), glue_dev=dev, glue_dev_mean=float(np.mean(dev))))
            ok = [t for t in tab if 'failed' not in t]; best = min(t['sel_cce'] for t in ok); ch = sorted([t for t in ok if t['sel_cce'] - best < .005], key=lambda t: (-t['sel_acc'], t['order']))[0]
            cell[arm] = dict(chosen_lr=ch['lr'], edge=ch['order'] in (0, len(tab) - 1), glue_dev=ch['glue_dev'], mean=ch['glue_dev_mean'], se=float(np.std(ch['glue_dev'], ddof=1) / math.sqrt(5)), table=tab)
        d = paired(cell['H32']['glue_dev'], cell['F']['glue_dev'])
        cell['H32_minus_F'] = d; cell['verdict'] = ('gain' if d['diff'] >= .3 and d['diff'] >= 2 * d['se'] else 'none' if abs(d['diff']) < .3 else 'loss' if d['diff'] <= -.3 and -d['diff'] >= 2 * d['se'] else 'undetermined')
        cell['per_lr_H32_minus_F'] = {f'{lr:g}': paired(a['glue_dev'], b['glue_dev']) for lr, a, b in zip(LRS, cell['H32']['table'], cell['F']['table']) if 'failed' not in a and 'failed' not in b}
        out['cells'][str(eps)] = cell
    (ROOT / f'reports/G9_{task}_supp.json').open('x').write(json.dumps(out, indent=1)); f = lambda p: f"{p['diff']:+.2f} ({p['se']:.2f})"
    for eps, c in out['cells'].items():
        for arm in ('F', 'H32'):
            print(f'eps {eps} {arm:4s} chosen lr {c[arm]["chosen_lr"]:g} edge {c[arm]["edge"]} glue_dev {c[arm]["mean"]:.2f} ({c[arm]["se"]:.2f}) vs Li {c[arm]["mean"] - LI[task][int(eps)]:+.2f}', [(t['lr'], round(t['sel_cce'], 4), round(t['sel_acc'], 2), round(t['glue_dev_mean'], 2)) for t in c[arm]['table'] if 'failed' not in t])
        print(f'eps {eps} H32 - F', f(c['H32_minus_F']), c['verdict'], '| per lr', {k: f(v) for k, v in c['per_lr_H32_minus_F'].items()})


if __name__ == '__main__':
    analyze(sys.argv[1])
