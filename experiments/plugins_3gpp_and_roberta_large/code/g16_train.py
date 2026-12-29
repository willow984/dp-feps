"""Single G16 run on the declared public splits."""
import argparse
import json
import time
from pathlib import Path

import torch

from g16_common import METHODS, MODEL_NAMES, PRIVACY, ROOT, SPLITS, check_run_id, dump, read_json
from g16_data import load
from g16_dp import Trainer, evaluate
from g16_model import Gpt2DP
from g16_roberta import RobertaDP

MODELS = {'rb': RobertaDP, 'rl': RobertaDP, 'gpt2': Gpt2DP}
COUNTS = {
    'rb': dict(adam=124697433, lora=294912, grape=41532249, feps=319865,
               adam_feps=86093945, lora_feps=294944, grape_feps=2928761),
    'rl': dict(adam=355412057, lora=786432, grape=58140761, feps=766073,
               adam_feps=303940729, lora_feps=786464, grape_feps=6669433),
    'gpt2': dict(adam=124439808, lora=294912, grape=41274624, feps=249632,
                 adam_feps=85842464, lora_feps=294944, grape_feps=2677280),
}


def build(row):
    model = MODELS[row['model']](row['method'], row)
    counts = model.counts()
    want = COUNTS[row['model']][row['method']]
    if sum(counts.values()) != want:
        raise SystemExit(f"STOP: {row['model']} {row['method']} coordinate mismatch: {counts} != {want}")
    return model


def validate(row):
    check_run_id(row['run_id'])
    p = PRIVACY
    assert (row['N'], row['q'], row['T'], row['delta'], row['C'], row['sigma']) == (
        p['N'], p['q'], p['T'], p['delta'], p['C'], p['sigma'][row['eps']])
    expected = ['public_select', 'explore_dev'] if row['stage'] in ('select', 'formal') else ['public_select']
    assert row['task'] == 'TGPP' and row['train_split'] == 'public_train' and row['eval_splits'] == expected
    if row['model'] not in MODEL_NAMES or row['method'] not in METHODS or row['stage'] not in ('select', 'formal', 'smoke'):
        raise ValueError('Unknown model, method or stage')
    smoke = row['run_id'].startswith('SMOKE_')
    if smoke != (row['stage'] == 'smoke') or (smoke and not 0 < row['max_steps'] <= row['T']) or (not smoke and row['max_steps'] is not None):
        raise ValueError('Only smoke runs can use short horizons')


def run(cfg):
    path = cfg.resolve()
    if path.parent not in (ROOT / 'configs/select', ROOT / 'configs/formal', ROOT / 'configs/smoke'):
        raise ValueError('Config must be in configs/{select,formal,smoke}')
    row = read_json(path)
    validate(row)
    if row['run_id'] != path.stem or row['stage'] != path.parent.name:
        raise ValueError(f'{path}: run ID or stage differs from config path')
    out = ROOT / 'results' / row['run_id']
    if out.exists():
        raise FileExistsError(out)
    train = load(row['model'], row['train_split'])
    evals = {s: load(row['model'], s) for s in row['eval_splits']}
    assert len(train) == row['N'] and all(not ({r['id'] for r in train} & {r['id'] for r in e}) for e in evals.values())
    if any(len(e) != SPLITS[s] for s, e in evals.items()):
        raise ValueError('Wrong evaluation size')
    model = build(row)
    tr = Trainer(model, row)
    out.mkdir()
    dump(out / 'config.json', row)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    steps = row['max_steps'] if row['stage'] == 'smoke' else row['T']
    with (out / 'events.jsonl').open('x') as f:
        for step in range(1, steps + 1):
            t0 = time.monotonic()
            idx = tr.sample(len(train))
            info = tr.step([train[i] for i in idx])
            torch.cuda.synchronize()
            f.write(json.dumps(dict(step=step, seconds=time.monotonic() - t0, **info), allow_nan=False) + '\n')
            f.write(json.dumps(dict(event='accountant_commit', step=step, q=row['q'], sigma=row['sigma'])) + '\n')
            f.flush()
    elapsed = time.monotonic() - start
    evaluations = {s: evaluate(model, records, row['eval_batch'], out / f'evaluation_{s}.jsonl') for s, records in evals.items()}
    dump(out / 'metrics.json', dict(status='complete', run_id=row['run_id'], steps=steps, accountant_events=steps,
                                   mean_step_seconds=elapsed / steps, coordinates=model.counts(),
                                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, evaluations=evaluations))
    print('DONE', row['run_id'], evaluations, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    run(parser.parse_args().config)
