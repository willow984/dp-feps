"""G17 TGPP plugin grids and the RoBERTa-large FEPS selection."""
import sys

from g16_common import PLUGINS, PRIVACY, ROOT, check_run_id, dump, geometry_path, read_json, result_ok
from g17_selection import RATIO, choose_plugin, plugin_grid, public_score, read_plan, save_plan

GRID = (2.5e-4, 5e-4, 1e-3, 2e-3)
LARGE_BASE = dict(adam=5e-5, lora=5e-4, grape=7.5e-5)
MICRO = {'rb': dict(adam=4, lora=8, grape=4, feps=8, adam_feps=4, lora_feps=8, grape_feps=4),
         'gpt2': dict(adam=4, lora=8, grape=4, feps=8, adam_feps=4, lora_feps=8, grape_feps=4),
         'rl': dict(adam=2, lora=8, grape=4, feps=8, adam_feps=2, lora_feps=8, grape_feps=4)}
G16 = ROOT.parents[1] / 'dpgrape_g16_3gpp_table1_claude_20261206'
SEED = 13


def row(model, method, stage, eps, seed, lr, ratio=RATIO, p_mult=1., vocab_lr=None):
    geo = geometry_path(model)
    plugin = method in PLUGINS
    has_tail = method == 'feps' or plugin
    if method == 'feps':
        ratio_tag = f'_t{ratio:g}_p{p_mult:g}'
        tail_lr = lr * ratio
    elif plugin:
        ratio_tag = f'_v{vocab_lr:g}'
        tail_lr = vocab_lr
    else:
        ratio_tag, tail_lr = '', None
    if has_tail:
        meta = read_json(geo / 'metadata.json')
        scale = meta['scale'] if model == 'gpt2' else meta['tail_scales']['H32']['scale']
    else:
        scale = None
    p = PRIVACY
    return dict(run_id=f'G17_TGPP_{model}_{method}_{stage}_e{eps}_lr{lr:g}{ratio_tag}_R{seed}',
                task='TGPP', model=model, method=method, stage=stage, eps=eps, sigma=p['sigma'][eps],
                N=p['N'], q=p['q'], T=p['T'], delta=p['delta'], C=p['C'], seed=seed, init_seed=seed,
                learning_rate=lr, tail_learning_rate=tail_lr, tail_ratio=ratio if method == 'feps' else None,
                p_lr_multiplier=p_mult if method == 'feps' else None, tail_scale=scale,
                geometry_dir=str(geo.relative_to(ROOT)) if has_tail else None, microbatch=MICRO[model][method],
                eval_batch=16, max_steps=None, train_split='public_train',
                eval_splits=['public_select'] if stage == 'smoke' else ['public_select', 'explore_dev'])


def write(rows, stage):
    dest = ROOT / 'configs' / stage
    dest.mkdir(exist_ok=True)
    for r in rows:
        p = dest / f'{r["run_id"]}.json'
        if p.exists():
            if read_json(p) != r:
                raise ValueError(f'{p}: different config already exists')
        else:
            dump(p, r)
    print(stage, len(rows), 'rows')


def inherited():
    return read_json(G16 / 'records/selection.json')


def plugin_inputs(model, method, previous):
    orig = method.removesuffix('_feps')
    return (previous[f'{model}:{orig}']['learning_rate'],
            previous[f'{model}:feps']['learning_rate'] * previous[f'{model}:feps']['tail_ratio'])


def plugin_rows(model, method, core_lr, center):
    return [row(model, method, 'select', 3, SEED, core_lr, vocab_lr=v) for v in plugin_grid(center)]


def select_rows(previous):
    rows = [r for m in ('rb', 'gpt2') for method in PLUGINS
            for r in plugin_rows(m, method, *plugin_inputs(m, method, previous))]
    return rows + [row('rl', 'feps', 'select', 3, SEED, lr) for lr in GRID]


def score(r):
    return public_score(ROOT / 'results' / r['run_id'], r, 'tokens', read_json)


def decide(grid, scores):
    best = min(scores, key=lambda lr: (scores[lr], lr))
    if len(scores) - len(grid) < 2:
        if best == min(scores):
            return 'extend', best / 2
        if best == max(scores):
            return 'extend', best * 2
    return 'settled', best


def large_feps(tried, score_fn):
    rates = sorted(set(GRID) | set(tried))
    rows = {lr: row('rl', 'feps', 'select', 3, SEED, lr) for lr in rates}
    scores = {lr: score_fn(r) for lr, r in rows.items()}
    if any(value is None for value in scores.values()):
        return dict(status='pending'), []
    status, lr = decide(GRID, scores)
    if status == 'extend':
        return dict(status='pending'), [row('rl', 'feps', 'select', 3, SEED, lr)]
    result = dict(status=status, learning_rate=lr, at_boundary=lr in (rates[0], rates[-1]),
                  scores={f'{k:g}': v for k, v in scores.items()})
    settings = [(RATIO, 1.), (1., 1.), (10., 1.), (RATIO, 4.)]
    candidates = [row('rl', 'feps', 'select', 3, SEED, lr, ratio, p) for ratio, p in settings]
    scores = [score_fn(r) for r in candidates]
    pending = [r for r, value in zip(candidates, scores) if value is None]
    if pending:
        return dict(result, status='pending'), pending
    best = min(range(len(candidates)), key=scores.__getitem__)
    return dict(result, row=candidates[best]), []


def large_tried(configs):
    return [r['learning_rate'] for r in configs if r['model'] == 'rl' and r['method'] == 'feps'
            and r['seed'] == SEED and (r['tail_ratio'], r['p_lr_multiplier']) == (RATIO, 1.)]


def selection(previous, configs, score_fn=score):
    groups, pending = {}, []
    large, jobs = large_feps(large_tried(configs), score_fn)
    groups['rl:feps'] = large
    pending += jobs
    for model in ('rb', 'gpt2', 'rl'):
        for method in PLUGINS:
            if model == 'rl':
                if not any(r['model'] == 'rl' and r['method'] == method for r in configs):
                    continue
                if large['status'] != 'settled':
                    raise ValueError('RoBERTa-large plugins require settled FEPS selection')
                lr, center = LARGE_BASE[method.removesuffix('_feps')], large['row']['tail_learning_rate']
            else:
                lr, center = plugin_inputs(model, method, previous)
            record, jobs = choose_plugin(center, lambda v: row(model, method, 'select', 3, SEED, lr, vocab_lr=v),
                                         score_fn, max_extensions=2)
            groups[f'{model}:{method}'] = record
            pending += jobs
    return groups, pending


def baseline_rows():
    return [row('rl', method, 'formal', eps, SEED, lr) for method, lr in LARGE_BASE.items() for eps in (1, 3, 8)]


def formal_feps(winner):
    return [row('rl', 'feps', 'formal', eps, winner['seed'], winner['learning_rate'],
                winner['tail_ratio'], winner['p_lr_multiplier']) for eps in (1, 8)]


def export(groups, results=ROOT / 'results', check=result_ok):
    values = {}
    for name, g in groups.items():
        if g['status'] != 'settled':
            raise ValueError(f'{name}: no selected result')
        r = g['row']
        if not check(r, results):
            raise ValueError(f'{r["run_id"]}: incomplete selected result')
        values[name] = dict(run_id=r['run_id'], **read_json(results / r['run_id'] / 'metrics.json')['evaluations']['explore_dev'])
    return values


def main():
    mode, *args = sys.argv[1:]
    if mode == 'select-rows':
        write(select_rows(inherited()), 'select')
    elif mode == 'formal-rows' and args == ['baselines']:
        rows = baseline_rows()
        write(rows, 'formal')
        save_plan(ROOT, 'formal', rows, dump)
    elif mode in ('choose', 'large-plugins', 'formal-rows', 'export-selected'):
        configs = [read_json(p) for p in sorted((ROOT / 'configs/select').glob('*.json'))]
        groups, pending = selection(inherited(), configs)
        if mode == 'choose':
            write(pending, 'select')
            dump(ROOT / 'records/selection.json', groups)
        elif mode == 'export-selected':
            import json
            print(json.dumps(export(groups), indent=1))
        else:
            g = groups['rl:feps']
            if g['status'] != 'settled':
                raise ValueError('RoBERTa-large FEPS selection has not settled')
            if mode == 'large-plugins':
                rows = [r for method in PLUGINS for r in plugin_rows('rl', method, LARGE_BASE[method.removesuffix('_feps')],
                                                                    g['row']['tail_learning_rate'])]
                write(rows, 'select')
            elif args == ['feps']:
                rows = formal_feps(g['row'])
                write(rows, 'formal')
                save_plan(ROOT, 'formal', rows, dump)
            else:
                raise ValueError('Use formal-rows baselines or formal-rows feps')
    else:
        raise ValueError(f'Unsupported command: {mode}')


if __name__ == '__main__':
    main()
