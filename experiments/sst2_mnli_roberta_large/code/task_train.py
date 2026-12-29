"""Claude 2026-11-17: one full-data plugin run for a task of full_spec.TASKS (adapted from Codex's SST-2 full_train.py; original in backups/).
Inputs data/formal/<task>/{private_full.json, glue_dev.json}, checked against data/formal/<task>/lock.json. The run id must be listed in the
authorization record row['authorization']; (N, q, sigma, delta, T, divisor) must equal the accounting record row['accounting'].
Evaluations: explore_dev at row['public_evaluation_steps'] (description only); glue_dev, public_select and explore_dev at the final step."""
import argparse
import json
import os
from pathlib import Path
import signal
import time
import traceback

parser = argparse.ArgumentParser()
parser.add_argument('--config', required=True)
args = parser.parse_args()
from settings import ROOT, read_json as read, dump, sha, setup_torch, model
from phase20_safety import install
row = read(args.config)
rid, task = row['run_id'], row['task']
install('plug_' + rid)
setup_torch()
from full_spec import validate_engine
validate_engine(row)
if rid not in read(ROOT / row['authorization'])['run_ids']:
    raise PermissionError('Run is not in its authorization record')
acc, lock = read(ROOT / row['accounting']), read(ROOT / f'data/formal/{task}/lock.json')
assert (row['N'], row['q'], row['sigma'], row['delta'], row['steps'], row['divisor']) == (acc['N'], acc['q'], acc['sigma'], acc['delta'], acc['logical_updates'], acc['divisor']) and row['N'] == lock['private_full']   # privacy contract
out = ROOT / 'results/runs' / rid
out.mkdir(parents=True, exist_ok=False)
import torch
from phase16_tasks import validate
from phase24_evaluation import records
from mechanism import Streams
from full_engine import Engine
from full_fast import Fast

dump(out / 'config.json', row)
start = time.time()
meta = dict(status='initializing', run_id=rid, task=task, method=row['method'], seed=row['seed'], pid=os.getpid(), gpu=os.environ['CUDA_VISIBLE_DEVICES'], started=start, completed_updates=0)
dump(out / 'metadata.json', meta)


def interrupt(*_):
    raise InterruptedError('Interrupted; outputs kept, no automatic retry')


for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, interrupt)
try:
    files = {name: ROOT / f'data/formal/{task}' / name for name in ('private_full.json', 'glue_dev.json')}
    for name, path in files.items():
        if sha(path) != lock['files'][name]:
            raise RuntimeError('Formal input changed: ' + name)
    train, dev = read(files['private_full.json']), read(files['glue_dev.json'])
    assert len(train) == row['N'] and len(dev) == lock['glue_dev']
    for record in train + dev:
        validate(record, task)
    evals = {s: records(task, s)[0] for s in ('public_select', 'explore_dev')}
    train_ids = {r['id'] for r in train}
    assert not train_ids & {r['id'] for r in dev} and not train_ids & {r['id'] for s in evals for r in evals[s]}   # data isolation
    net = model(row['seed'], model_name=row['model_name'])
    eng = Engine(net, row)
    fast = Fast(eng)
    streams = Streams()
    assert not streams.testing
    dump(out / 'manifest.json', eng.manifest())
    meta.update(status='running', protected_coordinates=eng.total_coordinates)
    dump(out / 'metadata.json', meta)
    seconds, sizes = 0., []
    torch.cuda.reset_peak_memory_stats()
    with (out / 'events.jsonl').open('x') as handle:
        for step in range(1, row['steps'] + 1):
            indices = torch.where(torch.rand(row['N'], generator=streams.sample) < row['q'])[0].tolist()
            clock = time.perf_counter()
            info = fast.step([train[i] for i in indices], streams, row['seed'] * 10**9 + step * 4096)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - clock
            seconds += elapsed
            sizes.append(len(indices))
            handle.write(json.dumps(dict(event='protected_update', step=step, records=len(indices), seconds=elapsed, **info)) + '\n')
            handle.write(json.dumps(dict(event='accountant_commit', step=step, q=row['q'], sigma=row['sigma'])) + '\n')
            handle.flush()
            if step in row['public_evaluation_steps']:
                m = fast.evaluate(evals['explore_dev'], out / f'evaluation_{step:04d}_explore_dev.jsonl')
                print('EVALUATION', rid, step, 'explore_dev', m['accuracy'], flush=True)
            if step % 10 == 0 or step == row['steps']:
                meta.update(completed_updates=step, training_seconds=seconds)
                dump(out / 'metadata.json', meta)
                print('PROGRESS', rid, f'{step}/{row["steps"]}', f'{seconds / step:.3f}s/step', flush=True)
    evaluation = fast.evaluate(dev, out / 'final_evaluation.jsonl')
    public = {s: fast.evaluate(evals[s], out / f'final_{s}.jsonl') for s in evals}
    eng.check_frozen()
    if eng.step_count != row['steps']:
        raise RuntimeError('Logical update/accounting count mismatch')
    metric = dict(status='complete', run_id=rid, task=task, method=row['method'], seed=row['seed'], steps=row['steps'], accountant_events=eng.step_count,
        N=row['N'], q=row['q'], divisor=row['divisor'], sigma=row['sigma'], delta=row['delta'], epsilon_upper=acc['epsilon_upper'], epsilon_target=acc['epsilon_target'],
        evaluation=evaluation, public=public, training_seconds=seconds, mean_step_seconds=seconds / row['steps'], total_seconds=time.time() - start,
        mean_batch=sum(sizes) / len(sizes), peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        secure_randomness=True, checkpoint_saved=False)
    dump(out / 'metrics.json', metric)
    meta.update(status='complete', finished=time.time())
    dump(out / 'metadata.json', meta)
    print('COMPLETE', rid, json.dumps(evaluation), flush=True)
except BaseException as error:
    meta.update(status='interrupted' if isinstance(error, InterruptedError) else 'failed', error=str(error), finished=time.time())
    dump(out / 'metadata.json', meta)
    (out / 'failure_traceback.txt').write_text(traceback.format_exc())
    raise
