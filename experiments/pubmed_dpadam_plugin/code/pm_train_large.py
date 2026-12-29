"""Claude 2026-11-23: RoBERTa-large copy (G9 doc section 23): unit F, large model and data, authorization records/authorization_20261123_large.json.
Original: DP-Adam + H32 on PubMed under the phase-16 protocol (EXPERIMENT.md). Same loop as train_phase16.py: per-record
accumulation through phase16_engine.PluginEngine (the code path of the published DP-Adam PubMed runs), Poisson sampling, secure streams,
dropout seed per record and step, one evaluation at the final step with phase16_tasks.evaluate. No model checkpoint is saved.
  python pm_train.py --config <row.json> [--smoke]   (smoke: two updates on public data, output under results/smoke/)"""
import argparse, json, os, signal, time, traceback
import torch
from settings import ROOT, read_json, dump, setup_torch, model
from phase16_tasks import data, evaluate
from phase16_engine import build, fingerprint
from phase16_spec import validate_context
from mechanism import Streams

p = argparse.ArgumentParser(); p.add_argument('--config', required=True); p.add_argument('--smoke', action='store_true'); a = p.parse_args()
row = read_json(a.config); rid = row['run_id']; public = row['stage'] == 'public'
if not a.smoke and rid not in read_json(ROOT / 'records/authorization_20261123_large.json')['run_ids']:
    raise PermissionError('Run is not in the authorization record')
assert row['method'] == 'DP-Adam-H32' and row['task'] == 'PM' and row['unit'] == 'F' and row['model_name'] == 'roberta-large'
validate_context(row)   # fixed N, q, divisor, C, steps, sigma, epsilon bound, delta of the PubMed protocol
assert (row['train_split'], row['evaluation_split']) == (('public_train', 'public_select') if public else ('private_train', 'confirmation')) and (public or not a.smoke)   # data isolation
steps = 2 if a.smoke else row['steps']
out = ROOT / 'results' / ('smoke' if a.smoke else row['stage']) / rid; out.mkdir(parents=True, exist_ok=False); dump(out / 'config.json', row)
meta = dict(status='initializing', run_id=rid, stage=row['stage'], seed=row['seed'], tail_candidate=row['tail_candidate'], pid=os.getpid(), gpu=os.environ['CUDA_VISIBLE_DEVICES'], started=time.time(), completed_updates=0)
dump(out / 'metadata.json', meta)


def stop(*_):
    raise InterruptedError('Interrupted; outputs kept, no retry')


for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, stop)
try:
    setup_torch(); torch.cuda.set_device(0); torch.cuda.set_per_process_memory_fraction(min(1., 24 * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
    train, ev = data('PM', 'roberta-large', row['train_split']), data('PM', 'roberta-large', row['evaluation_split'])
    assert len(train) == row['N'] and len(ev) == (row['public_select_size'] if public else row['confirmation_size']) and not {r['id'] for r in train} & {r['id'] for r in ev}   # data isolation
    net = model(row['seed'], model_name='roberta-large'); net.eval(); worker = build(net, row); before = fingerprint(net); streams = Streams(); assert not streams.testing
    meta.update(status='running', total_coordinates=worker.total_coordinates, core_coordinates=worker.core_coordinates, tail_coordinates=worker.tail_size); dump(out / 'metadata.json', meta)
    seconds = 0.; torch.cuda.reset_peak_memory_stats()
    with (out / 'events.jsonl').open('x') as events:
        for step in range(1, steps + 1):
            tick = time.monotonic(); net.train()
            indices = torch.where(torch.rand(row['N'], generator=streams.sample) < row['q'])[0].tolist()
            worker.begin_step()
            for index in indices:
                worker.accumulate(train[index], dropout_seed=row['seed'] * 10**9 + (step * 4 + 1) * 1024 + index)
            info = worker.finish_step(streams)
            if info['gaussian_events'] != 1 or info['divisor'] != row['divisor'] or worker.step_count != step:
                raise RuntimeError('Logical/accountant clock mismatch')
            torch.cuda.synchronize(); seconds += time.monotonic() - tick
            events.write(json.dumps(dict(step=step, event='protected_update', records=len(indices), **info)) + '\n')
            events.write(json.dumps(dict(step=step, event='accountant_commit', q=row['q'], sigma=row['sigma'])) + '\n'); events.flush()
            if step % 4 == 0 or step == steps:
                meta.update(completed_updates=step, training_seconds=seconds); dump(out / 'metadata.json', meta)
                print(f'PROGRESS {rid} {step}/{steps} {seconds / step:.2f}s/step', flush=True)
    metrics = evaluate(net, ev, 'PM', out / f'evaluation_step_{steps:04d}.jsonl'); worker.check_frozen()
    if fingerprint(net) != before:
        raise RuntimeError('Frozen parameters or buffers changed')
    dump(out / 'metrics.json', dict(status='complete', run_id=rid, stage=row['stage'], seed=row['seed'], tail_candidate=row['tail_candidate'], steps=steps, accountant_events=worker.step_count,
                                     evaluation=metrics, training_seconds=seconds, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))
    meta.update(status='complete', finished=time.time()); dump(out / 'metadata.json', meta); print('COMPLETE', rid, json.dumps(metrics), flush=True)
except BaseException as error:
    meta.update(status='interrupted' if isinstance(error, InterruptedError) else 'failed', error=str(error), finished=time.time()); dump(out / 'metadata.json', meta)
    (out / 'failure_traceback.txt').write_text(traceback.format_exc()); raise
