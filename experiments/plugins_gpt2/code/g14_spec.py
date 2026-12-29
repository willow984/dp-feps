"""GPT-2 plugin grids, public-only selection and explicit restricted plans."""
import sys
import time
from pathlib import Path

from g14_common import EVAL_SIZE, METHODS, PLUGINS, PRIVACY, ROOT, TASKS, check_run_id, config_sha, dump, read_json, result_ok
from g14_data import RESTRICTED
from g17_selection import choose_plugin, plugin_grid, public_score, read_plan, save_plan

G14 = ROOT.parents[1] / 'dpgrape_g14_gpt2_table1_claude_20261203'
SEED = 13
SELECT_METHODS = {'PMC': PLUGINS, 'SST2': PLUGINS, 'MNLI': ('lora_feps', 'grape_feps')}
FORMAL_METHODS = {'PMC': PLUGINS, 'MNLI': ('adam', 'adam_feps')}
MICRO = {'PMC': dict(adam=4, lora=8, grape=4, feps=8, adam_feps=4, lora_feps=8, grape_feps=4),
         'SST2': dict(adam=16, lora=32, grape=32, feps=32, adam_feps=16, lora_feps=32, grape_feps=32),
         'MNLI': dict(adam=8, lora=32, grape=32, feps=32, adam_feps=8, lora_feps=32, grape_feps=32)}
EVAL = {'PMC': 16, 'SST2': 128, 'MNLI': 64}
AUTH = ROOT / 'records/authorization_g17.json'


def row(task, method, stage, seed, lr, vocab_lr=None, *, eps=3):
    if task not in TASKS or method not in METHODS or stage not in ('select', 'formal', 'smoke'):
        raise ValueError('Unknown GPT-2 task, method or stage')
    if stage == 'select' and method not in SELECT_METHODS[task]:
        raise ValueError(f'{task}: unexpected selection method {method}')
    if stage == 'formal' and method not in FORMAL_METHODS.get(task, ()):
        raise ValueError(f'{task}: unexpected formal method {method}')
    if eps != 3 and (task, method, stage) != ('MNLI', 'adam', 'formal'):
        raise ValueError(f'{task}: only formal MNLI Adam uses additional privacy budgets')
    p = PRIVACY[task]
    geo = ROOT / f'data/{task}/geometry'
    if method in PLUGINS or method == 'feps':
        scale = read_json(geo / 'metadata.json')['scale']
        suffix = f'_v{vocab_lr:g}'
    else:
        scale, suffix = None, ''
    if task == 'PMC' and stage == 'formal':
        train, evals = 'private_train', ['confirmation']
    elif task in ('SST2', 'MNLI') and stage != 'smoke':
        train, evals = 'private_full', ['public_select', 'glue_dev']
    else:
        train, evals = 'public_train', ['public_select']
    group = 'G18' if task == 'MNLI' else 'G17'
    return dict(run_id=f'{group}_{task}_gpt2_{method}_{stage}_e{eps}_lr{lr:g}{suffix}_R{seed}', task=task, model='gpt2',
                method=method, stage=stage, eps=eps, sigma=p['sigma'][eps], N=p['N'], q=p['q'], T=p['T'],
                max_steps=None, delta=p['delta'], C=p['C'], seed=seed, init_seed=seed,
                learning_rate=lr, tail_learning_rate=vocab_lr, p_lr_multiplier=1. if method == 'feps' else None,
                tail_scale=scale, geometry_dir=str(geo.relative_to(ROOT)) if scale is not None else None,
                microbatch=MICRO[task][method], eval_batch=EVAL[task], train_split=train, eval_splits=evals)


def canonical(r):
    return row(r['task'], r['method'], r['stage'], r['seed'], r['learning_rate'], r['tail_learning_rate'], eps=r['eps'])


def inherited():
    return read_json(G14 / 'records/selection_g14.json')['groups']


def vocab_center(task, previous):
    tail = previous[f'{task}:feps']
    return tail['learning_rate'] * tail['tail_ratio']


def inputs(task, method, previous):
    original = method.removesuffix('_feps')
    return previous[f'{task}:{original}']['learning_rate'], vocab_center(task, previous)


def select_rows(task, previous):
    candidates = []
    for method in SELECT_METHODS[task]:
        lr, center = inputs(task, method, previous)
        candidates.extend(row(task, method, 'select', SEED, lr, v) for v in plugin_grid(center))
    return candidates


def score(r):
    kind = 'causal_counts' if r['task'] == 'PMC' else 'classification'
    return public_score(ROOT / 'results' / r['run_id'], r, kind, read_json, EVAL_SIZE[r['task'], 'public_select'])


def selection(task, previous, score_fn=score):
    groups, new = {}, []
    for method in SELECT_METHODS[task]:
        lr, center = inputs(task, method, previous)
        result, jobs = choose_plugin(center, lambda v: row(task, method, 'select', SEED, lr, v), score_fn,
                                     max_extensions=0 if task == 'MNLI' else 2)
        groups[method] = result
        new.extend(jobs)
    return groups, new


def winners(groups):
    rows = []
    for g in groups.values():
        if g['status'] != 'settled':
            raise ValueError('Plugin selection has not settled')
        rows.append(g['row'])
    return rows


def formal_rows(groups):
    return [row('PMC', r['method'], 'formal', r['seed'], r['learning_rate'], r['tail_learning_rate'])
            for r in winners(groups)]


def mnli_formal_rows(previous):
    lr = previous['SST2:adam']['learning_rate']
    center = vocab_center('MNLI', previous)
    return [row('MNLI', 'adam', 'formal', SEED, lr, eps=eps) for eps in (1, 3, 8)] + [
        row('MNLI', 'adam_feps', 'formal', SEED, lr, center)]


def export(groups, results=ROOT / 'results', check=result_ok):
    values = {}
    for r in winners(groups):
        if not check(r, results):
            raise ValueError(f'{r["run_id"]}: incomplete selected result')
        metric = read_json(results / r['run_id'] / 'metrics.json')['evaluations']['glue_dev']
        values[r['method']] = dict(run_id=r['run_id'], **metric)
    return values


def write_plan(stage, rows):
    directory = ROOT / 'configs' / stage
    directory.mkdir(exist_ok=True)
    for r in rows:
        path = directory / f'{r["run_id"]}.json'
        if path.exists():
            if read_json(path) != r:
                raise ValueError(f'{path}: different config already exists')
        else:
            dump(path, r)
    prefix = 'mnli_' if rows[0]['task'] == 'MNLI' else ''
    return save_plan(ROOT, stage, rows, dump, prefix=prefix)


def read_run_plan(arg):
    mnli = Path(arg).name.startswith('mnli_')
    stage, rows = read_plan(ROOT, arg, ('select', 'formal'), read_json, check_run_id,
                            prefix='mnli_' if mnli else '')
    if any((r['task'] == 'MNLI') != mnli for r in rows):
        raise ValueError(f'{arg}: MNLI runs require a separate MNLI plan')
    return stage, rows


def restricted(row):
    return bool({row['train_split'], *row['eval_splits']} & RESTRICTED)


def unapproved(rows, hashes):
    return [r['run_id'] for r in rows if restricted(r) and hashes.get(r['run_id']) != config_sha(r)]


def approval_hashes():
    if not AUTH.exists():
        return {}
    return read_json(AUTH)['config_sha256']


def authorize(arg, words):
    if not words.strip():
        raise ValueError("Pass the user's explicit approval")
    _, rows = read_run_plan(arg)
    if not all(r == canonical(r) and restricted(r) for r in rows):
        raise ValueError('Authorize a plan of canonical restricted rows')
    if AUTH.exists():
        record = read_json(AUTH)
    else:
        record = dict(approvals=[], config_sha256={})
    if any(r['run_id'] in record['config_sha256'] or (ROOT / 'results' / r['run_id']).exists() for r in rows):
        raise ValueError('Plan contains an already approved or completed row')
    hashes = {r['run_id']: config_sha(r) for r in rows}
    record['config_sha256'].update(hashes)
    record['approvals'].append(dict(time=time.strftime('%Y-%m-%d %H:%M:%S %Z'), plan=arg, user_words=words, config_sha256=hashes))
    dump(AUTH, record)


def main():
    mode, *args = sys.argv[1:]
    if mode == 'select-rows':
        previous = inherited()
        for task in ('PMC', 'SST2'):
            write_plan('select', select_rows(task, previous))
    elif mode == 'mnli-plans':
        previous = inherited()
        write_plan('select', select_rows('MNLI', previous))
        write_plan('formal', mnli_formal_rows(previous))
    elif mode == 'authorize':
        authorize(args[0], ' '.join(args[1:]))
    elif mode == 'choose':
        task, = args
        groups, jobs = selection(task, inherited())
        dump(ROOT / 'records' / f'selection_{task}.json', groups)
        if jobs:
            write_plan('select', jobs)
        print({name: g['status'] for name, g in groups.items()})
    elif mode == 'formal-rows':
        groups, _ = selection('PMC', inherited())
        write_plan('formal', formal_rows(groups))
    elif mode == 'export-selected':
        import json
        task, = args or ['SST2']
        groups, _ = selection(task, inherited())
        print(json.dumps(export(groups), indent=1))
    else:
        raise ValueError(f'Unsupported command: {mode}')


if __name__ == '__main__':
    main()
