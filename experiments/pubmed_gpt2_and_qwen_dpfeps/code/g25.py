"""Generate or CPU-check one public or formal batch per process (the two engines share module names)."""
import argparse
import math
import sys
from pathlib import Path
from unittest.mock import patch

parser = argparse.ArgumentParser()
parser.add_argument('model', choices=['gpt2', 'qwen'])
parser.add_argument('mode', choices=['build', 'check', 'build-formal', 'check-formal'])
args = parser.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent / args.model))
from g14_common import ROOT, SOURCE, dump, read_json

if args.model == 'gpt2':
    from g14_spec import formal_row, public_row, TAIL_RATIO as ratio
    from g14_train import validate, load, Gpt2DP, Trainer
else:
    from qwen import formal_row, row as public_row, RATIO as ratio, validate, load, build, Trainer

directory = ROOT / 'configs' / args.model
formal_dir = ROOT / 'configs' / ('formal_' + args.model)


def grid():
    scale = read_json(SOURCE / 'data/PMC/geometry/metadata.json')['scale']
    if args.model == 'gpt2':
        lr = 2.5e-4
        seeds = (13, 42, 2026)
        choices = {'G0': (lr, scale, lr * ratio), 'G1': (lr, 10 * scale, lr * ratio),
                   'G2': (lr, 1., lr * ratio), 'G3': (lr, 1., lr)}
    else:
        low, high = 6.25e-5, 1.25e-4
        seeds = (13, 42)
        choices = {'Q0': (low, scale, low * ratio), 'Q1': (high, scale, high * ratio),
                   'Q2': (low, scale, 6.25e-4), 'Q3': (low, 1., low * ratio), 'Q4': (high, 1., 6.25e-4)}
    for candidate, rates in choices.items():
        for seed in seeds:
            yield public_row(candidate, seed, *rates)


def compare_g0(row):
    old = read_json(SOURCE / 'configs/select/G14_PMC_feps_public_e3_lr0.00025_t3.16228_p1_R13.json')
    changes = [k for k in old if row[k] != old[k] or type(row[k]) != type(old[k])]
    print('G0', len(old), 'original fields, changed', changes, 'added', sorted(row.keys() - old.keys()))
    if changes != ['run_id'] or row.keys() - old.keys() != {'candidate'}:
        raise ValueError('G0 differs from the G14 reference')


def check_trainer(row):
    import torch
    # Exercise the actual local weights and direction matrices; replace only the loader's device transfer.
    with patch.object(torch.nn.Module, 'cuda', torch.nn.Module.cpu):
        model = Gpt2DP('feps', 'PMC', row) if args.model == 'gpt2' else build(row)
        tr = Trainer(model, row)
    expected = {'block': row['C'] * math.sqrt(.99), 'vocab': row['C'] * .1}
    rates = {'block': row['learning_rate'], 'vocab': row['tail_learning_rate']}
    errors = [abs(tr.scale - row['tail_scale']), abs(tr.sigma * tr.C - row['sigma'] * row['C'])]
    errors += [abs(tr.caps[g] - cap) for g, cap in expected.items()]
    errors += [abs(tr.lr[k] - rates[model.group[k]]) for k in model.theta]
    if model.E0.device.type != 'cpu' or model.group['H:A'] != 'vocab' or max(errors) != 0:
        raise ValueError((tr.scale, tr.lr['H:A'], tr.caps, max(errors)))
    print(row['run_id'], 'scale', tr.scale, 'block', row['learning_rate'], 'tail', tr.lr['H:A'], 'caps', tr.caps,
          'noise std', tr.sigma * tr.C, 'max error', max(errors), 'threads', torch.get_num_threads())


def check():
    paths = sorted(directory.glob('*.json'))
    rows = [validate(f) for f in paths]
    expected = list(grid())
    if args.model == 'gpt2':
        expected += [public_row('G4', seed, 2.5e-4, 1., 7.90569415e-5) for seed in (13, 42, 2026)]
    expected.sort(key=lambda r: r['run_id'])
    if rows != expected or any(f.stem != r['run_id'] for f, r in zip(paths, rows)):
        raise ValueError('Grid differs from generated rows')
    train, select = (load('PMC', s) for s in ('public_train', 'public_select'))
    assert len(train) == rows[0]['N'] and len(select) == 256
    assert not {r['id'] for r in train} & {r['id'] for r in select}
    print(args.model, 'validated', len(rows), 'microbatch', rows[0]['microbatch'], 'public', len(train), len(select))
    if args.model == 'gpt2':
        compare_g0(rows[0])
    candidate = 'G2' if args.model == 'gpt2' else 'Q4'
    path = next(directory.glob(f'G25_{candidate}_*_R13.json'))
    short = validate(path, two_steps=True)
    if short['max_steps'] != 2 or short['run_id'] != path.stem + '_2steps':
        raise ValueError('Incorrect short run')
    check_trainer(validate(path))


def formal_grid():
    for eps in (1, 3, 8):
        if args.model == 'gpt2':
            for seed in (13, 42, 2026, 7, 1234, 11, 23, 101):
                yield formal_row(eps, seed)
        else:
            for seed in (13, 42):
                yield formal_row('feps', eps, seed)
            for method in ('adam', 'lora', 'grape'):
                yield formal_row(method, eps, 42)


def reference(r):
    eps, seed, method = r['eps'], r['seed'], r['method']
    if args.model == 'gpt2':
        rid = f'G14_PMC_feps_formal_e{eps}_lr0.00025_t3.16228_p1_R{seed}'
        return read_json(SOURCE / 'configs/formal' / (rid + '.json'))
    summary = read_json(SOURCE / 'records/lrsel_20261212_summary.json')['summary']
    rid = summary['PMC:' + method]['runs'][str(eps)]
    return read_json(SOURCE / 'results' / rid / 'config.json')


def check_formal():
    from collections import Counter
    paths = sorted(formal_dir.glob('*.json'))
    rows = [validate(p) for p in paths]
    if rows != sorted(formal_grid(), key=lambda r: r['run_id']):
        raise ValueError('Unexpected formal configuration set')
    changes = Counter()
    for path, r in zip(paths, rows):
        old = reference(r)
        if r.keys() != old.keys() or path.stem != r['run_id']:
            raise ValueError(path)
        diff = {k for k in old if old[k] != r[k] or type(old[k]) != type(r[k])}
        expected = {'run_id'}
        if r['method'] == 'feps':
            expected.add('tail_scale')
        if args.model == 'gpt2':
            expected.update(('tail_learning_rate', 'tail_ratio'))
        elif r['seed'] != 13:
            expected.update(('seed', 'init_seed'))
        if diff != expected:
            raise ValueError((path, diff))
        changes[(r['method'], tuple(sorted(diff)))] += 1
    print(args.model, 'validated', len(rows), changes)
    for r in rows:
        if r['method'] == 'feps' and r['seed'] == 13:
            check_trainer(r)


if args.mode == 'build-formal':
    formal_dir.mkdir()
    for r in formal_grid():
        dump(formal_dir / (r['run_id'] + '.json'), r)
elif args.mode == 'check-formal':
    check_formal()
elif args.mode == 'build':
    directory.mkdir(exist_ok=True)
    for row in grid():
        dump(directory / (row['run_id'] + '.json'), row)
else:
    check()
