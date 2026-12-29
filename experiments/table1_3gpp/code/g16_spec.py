"""G14's accuracy-first grid, separately for each model, on TGPP public data."""
import re
import sys

from g16_common import METHODS, MODEL_NAMES, PRIVACY, ROOT, data_path, dump, read_json, result_ok

GRID = {'adam': (5e-5, 1e-4, 2e-4, 4e-4), 'lora': (2.5e-4, 5e-4, 1e-3, 2e-3),
        'grape': (7.5e-5, 1.5e-4, 3e-4, 6e-4), 'feps': (2.5e-4, 5e-4, 1e-3, 2e-3)}
TAIL_RATIO = 3.16227766
MICRO = {'rb': {'adam': 4, 'lora': 8, 'grape': 4, 'feps': 8},
         'gpt2': {'adam': 4, 'lora': 8, 'grape': 4, 'feps': 8}}
GROUPS = [(m, method) for m in MODEL_NAMES for method in METHODS]


def row(model, method, stage, eps, seed, lr, ratio=TAIL_RATIO, p_mult=1., p_div=None):
    feps = method == 'feps'
    geo = data_path(model) / 'geometry'
    tag = (f'_t{ratio:g}_p{p_mult:g}' if feps else '') + (f'_pdiv{p_div:g}' if p_div else '')
    if feps:
        meta = read_json(geo / 'metadata.json')
        scale = meta['tail_scales']['H32']['scale'] if model == 'rb' else meta['scale']
    else:
        scale = None
    p = PRIVACY
    return dict(run_id=f'G16_TGPP_{model}_{method}_{stage}_e{eps}_lr{lr:g}{tag}_R{seed}', task='TGPP', model=model,
                method=method, stage=stage, eps=eps, sigma=p['sigma'][eps], N=p['N'], q=p['q'], T=p['T'],
                delta=p['delta'], C=p['C'], seed=seed, init_seed=seed, learning_rate=lr,
                tail_learning_rate=lr * ratio if feps else None, tail_ratio=ratio if feps else None,
                p_lr_multiplier=p_mult if feps else None, tail_scale=scale,
                geometry_dir=str(geo.relative_to(ROOT)) if feps else None, microbatch=MICRO[model][method], eval_batch=16,
                max_steps=None, train_split='public_train',
                eval_splits=['public_select', 'explore_dev'] if stage == 'formal' else ['public_select'],
                **({'p_init_divisor': p_div} if p_div else {}))


def write(rows, stage):
    dest = ROOT / 'configs' / stage
    dest.mkdir(exist_ok=True)
    for r in rows:
        p = dest / f'{r["run_id"]}.json'
        if p.is_file():
            if read_json(p) != r:
                raise ValueError(f'{p}: config already exists with different contents')
        else:
            dump(p, r)
    print(stage, len(rows), 'rows')


def select_rows(seed=13):
    return [row(m, method, 'select', 3, seed, lr) for m, method in GROUPS for lr in GRID[method]]


def decide(grid, scores):
    best = min(scores, key=lambda lr: (scores[lr], lr))
    lo, hi = grid[0] / 2, grid[-1] * 2
    if best == grid[0] and lo not in scores:
        return 'extend', lo
    if best == grid[-1] and hi not in scores:
        return 'extend', hi
    return 'unresolved' if best in (min(scores), max(scores)) else 'settled', best


def score(r):
    path = ROOT / 'results' / r['run_id'] / 'metrics.json'
    if not path.is_file():
        return None
    if not result_ok(r):
        raise ValueError(f'{r["run_id"]}: incomplete result or wrong config')
    e = read_json(path)['evaluations']['public_select']
    return -e['token_accuracy'], e['document_mean_loss']


def resolve(model, method, seed, tried, score_fn):
    grid = GRID[method]
    base = {lr: row(model, method, 'select', 3, seed, lr) for lr in sorted(set(grid) | set(tried))}
    scores = {lr: score_fn(r) for lr, r in base.items()}
    if any(s is None for s in scores.values()):
        return dict(status='pending'), []
    status, lr = decide(grid, scores)
    if status == 'extend':
        return dict(status='pending'), [row(model, method, 'select', 3, seed, lr)]
    record = dict(status=status, learning_rate=lr, scores={f'{k:g}': v for k, v in scores.items()})
    if status == 'settled' and method == 'feps':
        settings = [(TAIL_RATIO, 1.), (1., 1.), (10., 1.), (TAIL_RATIO, 4.)]
        candidates = [row(model, method, 'select', 3, seed, lr, *s) for s in settings]
        scores2 = [score_fn(r) for r in candidates]
        pending = [r for r, s in zip(candidates, scores2) if s is None]
        if pending:
            return dict(record, status='pending'), pending
        index = min(range(len(candidates)), key=scores2.__getitem__)
        ratio, p_mult = settings[index]
        record.update(tail_ratio=ratio, p_lr_multiplier=p_mult,
                      stage2_scores=dict(zip((r['run_id'] for r in candidates), scores2)))
    return record, []


def selection(seed=13):
    paths = sorted((ROOT / 'configs/select').glob('*.json'))
    configs = [read_json(p) for p in paths]
    groups, new = {}, []
    for model, method in GROUPS:
        candidates = [r for r in configs if (r['model'], r['method'], r['seed']) == (model, method, seed) and 'p_init_divisor' not in r]
        tried = [r['learning_rate'] for r in candidates
                 if method != 'feps' or (r['tail_ratio'], r['p_lr_multiplier']) == (TAIL_RATIO, 1.)]
        record, jobs = resolve(model, method, seed, tried, score)
        groups[f'{model}:{method}'] = record
        new.extend(jobs)
    return groups, new


def formal_list(groups, seeds=(13,)):
    """Formal rows of the given groups. DP-FEPS groups must be settled. A baseline group may also be 'unresolved' (best rate at the
    grid edge): user decision 2026-12-07 (before 01:31), baselines are not tuned beyond the completed selection and use its best rate."""
    rows = []
    for key, record in groups.items():
        model, method = key.split(':')
        if (model, method) not in GROUPS or record['status'] not in (('settled',) if method == 'feps' else ('settled', 'unresolved')):
            raise ValueError(f'{key}: formal rows require a settled DP-FEPS group or a settled / unresolved baseline group')
        settings = (record['tail_ratio'], record['p_lr_multiplier']) if method == 'feps' else ()
        for eps in (1, 3, 8):
            for seed in seeds:
                rows.append(row(model, method, 'formal', eps, seed, record['learning_rate'], *settings))
    return rows


def plan_file(arg):
    path = (ROOT / arg).resolve()
    if path.parent != ROOT / 'records' or not re.fullmatch(r'formal_plan_\d+\.json', path.name):
        raise ValueError('Expected records/formal_plan_<number>.json')
    return path


def plan_rows(plan, config_dir=ROOT / 'configs/formal'):
    if not plan['run_ids'] or len(set(plan['run_ids'])) != len(plan['run_ids']):
        raise ValueError('Formal plan is empty or repeats a run ID')
    rows = formal_list(plan['groups'], tuple(plan['seeds']))
    if [r['run_id'] for r in rows] != plan['run_ids']:
        raise ValueError('Formal plan does not match its settled groups')
    for r in rows:
        if read_json(config_dir / f'{r["run_id"]}.json') != r:
            raise ValueError(f'{r["run_id"]}: formal config differs from the plan')
    return rows


def main():
    mode, *args = sys.argv[1:]
    if mode == 'select-rows':
        write(select_rows(), 'select')
    elif mode == 'extend':
        model, method, *rates = args
        if (model, method) not in GROUPS:
            raise ValueError('Unknown group')
        write([row(model, method, 'select', 3, 13, float(lr)) for lr in rates], 'select')
    elif mode in ('choose', 'formal-rows'):
        groups, new = selection()
        if mode == 'choose':
            write(new, 'select')
            dump(ROOT / 'records/selection.json', groups)
            print({key: r['status'] for key, r in groups.items()})
        else:
            chosen = {k: r for k, r in groups.items() if r['status'] == 'settled'} if args == ['settled'] else groups if args == ['all'] else {k: groups[k] for k in args}
            if not chosen:
                raise ValueError('No settled groups specified')
            rows = formal_list(chosen)
            write(rows, 'formal')
            path = ROOT / 'records' / f'formal_plan_{len(list((ROOT / "records").glob("formal_plan_*.json"))) + 1}.json'
            dump(path, dict(groups=chosen, seeds=[13], run_ids=[r['run_id'] for r in rows]))
            print(path.relative_to(ROOT))
    else:
        raise ValueError(f'Unknown command: {mode}')


if __name__ == '__main__':
    main()
