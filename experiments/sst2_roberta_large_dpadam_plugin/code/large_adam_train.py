"""Claude 2026-11-27: one RoBERTa-large full SST-2 DP-Adam + H32 run, or a two-step public smoke test (from claude_adam2_train.py)."""
import argparse
import json
import os
from pathlib import Path
import signal
import time
import traceback
from full_contract import ROOT, read, sha

parser = argparse.ArgumentParser()
parser.add_argument('--config', required=True)
parser.add_argument('--public-smoke', action='store_true')
args = parser.parse_args()
from full_guard import public, formal
if args.public_smoke:
    public('runner_public')
else:
    formal('runner_formal')
    lock = read(ROOT / 'records/source_G9_data_lock.json')
    for name in ('private_full.json', 'glue_dev.json'):
        if sha(ROOT / 'data/formal' / name) != lock['files'][name]:
            raise RuntimeError('Formal input differs from G9: ' + name)
from full_spec import validate_engine
row = read(args.config)
validate_engine(row)
acc = read(ROOT / 'records/accounting_G9_SST2_eps3.json')
assert (row['N'], row['q'], row['sigma'], row['delta'], row['steps'], row['divisor'], row['C']) == (acc['N'], acc['q'], acc['sigma'], acc['delta'], acc['logical_updates'], acc['divisor'], .5)   # privacy parameters = accounting
rid = row['run_id']
auth_path = ROOT / row['authorization']
if rid not in read(auth_path)['run_ids'] or row['method'] != 'A-H32':
    raise PermissionError('Run is not in the Claude round authorization')
if args.public_smoke:
    row = dict(row, N=1024, q=1., steps=2, train_split='public_train', evaluation_split='public_select', public_data_only=True)
    rid = 'SMOKE_' + rid
out = ROOT / ('checks/runner' if args.public_smoke else 'results/runs') / rid
out.mkdir(parents=True, exist_ok=False)
import torch
from settings import setup_torch, model, dump
from phase16_tasks import data, validate
from mechanism import Streams
from full_engine import Engine
from full_fast import Fast

setup_torch()
dump(out / 'config.json', row)
start = time.time()
meta = dict(status='initializing', run_id=rid, method=row['method'], seed=row['seed'], pid=os.getpid(),
    gpu=os.environ['CUDA_VISIBLE_DEVICES'], started=start, completed_updates=0,
    public_data_only=args.public_smoke, authorization_sha256=None if args.public_smoke else sha(auth_path))
dump(out / 'metadata.json', meta)


def interrupt(*_):
    raise InterruptedError('Interrupted; preserve all outputs, no automatic retry')


for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, interrupt)
try:
    if args.public_smoke:
        train = data('SST2', 'roberta-base', 'public_train')
        dev = data('SST2', 'roberta-base', 'public_select')
    else:
        train = read(ROOT / 'data/formal/private_full.json')
        dev = read(ROOT / 'data/formal/glue_dev.json')
    assert len(train) == row['N'] and len(dev) == (256 if args.public_smoke else 872)
    assert not {r['id'] for r in train}.intersection(r['id'] for r in dev)
    for record in train + dev:
        validate(record, 'SST2')
    net = model(row['seed'], model_name=row['model_name'])
    eng = Engine(net, row)
    fast = Fast(eng)
    streams = Streams()
    assert not streams.testing
    dump(out / 'manifest.json', eng.manifest())
    meta.update(status='running', protected_coordinates=eng.total_coordinates)
    dump(out / 'metadata.json', meta)
    seconds = 0.
    torch.cuda.reset_peak_memory_stats()
    with (out / 'events.jsonl').open('x') as handle:
        for step in range(1, row['steps'] + 1):
            indices = torch.where(torch.rand(row['N'], generator=streams.sample) < row['q'])[0].tolist()
            clock = time.perf_counter()
            info = fast.step([train[i] for i in indices], streams, row['seed'] * 10**9 + step * 4096)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - clock
            seconds += elapsed
            handle.write(json.dumps(dict(event='protected_update', step=step, seconds=elapsed, **info)) + '\n')
            handle.write(json.dumps(dict(event='accountant_commit', step=step, q=row['q'], sigma=row['sigma'])) + '\n')
            handle.flush()
            if step % 10 == 0 or step == row['steps']:
                meta.update(completed_updates=step, training_seconds=seconds)
                dump(out / 'metadata.json', meta)
                print('PROGRESS', rid, f'{step}/{row["steps"]}', f'{seconds / step:.3f}s/step', flush=True)
    evaluation = fast.evaluate(dev, out / 'final_evaluation.jsonl')
    public_select = fast.evaluate(data('SST2', 'roberta-base', 'public_select'), out / 'public_select_evaluation.jsonl')
    eng.check_frozen()
    if eng.step_count != row['steps']:
        raise RuntimeError('Logical update/accounting count mismatch')
    metric = dict(status='complete', run_id=rid, method=row['method'], seed=row['seed'],
        steps=row['steps'], accountant_events=eng.step_count, N=row['N'], q=row['q'], divisor=row['divisor'],
        sigma=row['sigma'], delta=row['delta'], epsilon_upper=None if args.public_smoke else 3.,
        public_data_only=args.public_smoke, secure_randomness=True, evaluation=evaluation,
        training_seconds=seconds, mean_step_seconds=seconds / row['steps'], total_seconds=time.time() - start,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        dropout='record_local_splitmix64_p_unchanged', checkpoint_saved=False,
        authorization_sha256=meta['authorization_sha256'], evaluation_sha256=sha(out / 'final_evaluation.jsonl'), public_select=public_select)
    dump(out / 'metrics.json', metric)
    meta.update(status='complete', finished=time.time())
    dump(out / 'metadata.json', meta)
    print('COMPLETE', rid, json.dumps(evaluation), flush=True)
except BaseException as error:
    meta.update(status='interrupted' if isinstance(error, InterruptedError) else 'failed', error=str(error), finished=time.time())
    dump(out / 'metadata.json', meta)
    (out / 'failure_traceback.txt').write_text(traceback.format_exc())
    raise
