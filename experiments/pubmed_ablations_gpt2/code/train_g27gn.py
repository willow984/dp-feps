"""G27 Figure-6 copy of train_g27g.py (2026-12-19, Claude): job list configs/jobs_g27gn.json; otherwise identical to train_g27g.py."""
"""One G12 job (GPT-2-small, PubMed continuation; copied from phase 18 on 2026-11-27: job list configs/jobs_g12.json, R1-Ew arm, the embedding matrix is not saved)."""
import argparse, gc, json, os, signal, subprocess, threading, time
from pathlib import Path

import torch

from settings import ROOT, dump, read_json, setup_torch, sha
from phase18_tasks import data, logits, evaluate, loss_fn, relative_data, generate_e2e
from phase18_engine import trainable_state
from g27g_engine import build   # G27 (2026-12-18): k x r tails
from phase18_model import load as model
from mechanism import Streams


def gpu_monitor(meta_path, stop, record, period=600):
    """Log every compute process on this job's physical GPU; flag foreign ones."""
    index = (os.environ.get('CUDA_VISIBLE_DEVICES') or '0').split(',')[0]
    try:
        uuid = subprocess.run(['nvidia-smi', '-i', index, '--query-gpu=uuid', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # monitoring must never stop training
        record['monitor_error'] = repr(e); return
    record['gpu_uuid'] = uuid
    me = os.getpid()
    while True:
        try:
            out = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=30).stdout
            foreign = []
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(',')]
                if len(parts) < 3 or parts[0] != uuid or int(parts[1]) == me:
                    continue
                pid = int(parts[1]); user = None
                try:
                    uid = [l for l in Path(f'/proc/{pid}/status').read_text().splitlines() if l.startswith('Uid:')][0].split()[1]
                    import pwd; user = pwd.getpwuid(int(uid)).pw_name
                except Exception:
                    pass
                foreign.append(dict(pid=pid, user=user, used_mib=parts[2]))
            stamp = dict(unix=time.time(), foreign=foreign)
            record['samples'].append(stamp)
            if foreign:
                record['gpu_shared'] = True
        except Exception as e:
            record['monitor_error'] = repr(e)
        if stop.wait(period):
            return


def run(args):
    check = args.check_mode is not None
    jobs = read_json(ROOT / 'configs/jobs_g27gn.json')['jobs']   # G27 (2026-12-18): G27 GPT-2 job list only
    rows = [r for r in jobs if r['run_id'] == args.run_id]
    if len(rows) != 1:
        raise ValueError('Unknown or duplicate run id ' + args.run_id)
    row = rows[0]
    if check:
        out = Path(args.check_output).resolve()
        if not out.is_relative_to((ROOT / 'checks').resolve()):
            raise ValueError('Check output must stay inside checks/')
        steps = 20 if args.check_mode == 'benchmark' else 2
    else:
        out = ROOT / 'results' / row['stage'] / row['run_id']; steps = row['steps']
    if not check:
        for ref, field in row['required_locks']:
            lock = read_json(ROOT / ref)
            if lock['selected'] != row[field] or not lock['selection_did_not_access_confirmation']:
                raise RuntimeError('Job is not consistent with the locked public selection ' + ref)
    out.mkdir(parents=True, exist_ok=False)
    if row.get('nonprivate'):
        assert row['sigma'] == 0 and row['accounting_receipt_path'] is None   # non-private reference: no DP claim
    else:
        accounting = read_json(ROOT / row['accounting_receipt_path'])
        if accounting.get('status') != 'passed' or abs(accounting['sigma'] - row['sigma']) > 0 or accounting['logical_updates'] != row['steps']:
            raise RuntimeError('Accounting receipt does not match job')
    meta = dict(status='initializing', phase=18, run_id=row['run_id'], unit=row['unit'], task=row['task'],
                model_name=row['model_name'], method=row['method'], stage=row['stage'], candidate=row['candidate'], core_candidate=row['core_candidate'],
                tail_candidate=row['tail_candidate'], seed=row['seed'], check_mode=args.check_mode, requested_updates=steps, completed_updates=0,
                accountant_events=0, planned_horizon=row['steps'], sigma=row['sigma'], q=row['q'], N=row['N'],
                C=row['C'], delta=row['delta'], divisor=row['divisor'], epsilon_upper=row['epsilon_upper'],
                tail_scale=row['tail_scale'], required_locks=row['required_locks'],
                train_split=row['train_split'], evaluation_split=row['evaluation_split'],
                public_data_only=check or row['stage'] == 'public', confirmation_evaluated=False,
                secure_randomness=True, from_original_pretrained=True, raw_gradients_saved=False,
                sample_indices_saved=False, pid=os.getpid(), gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
                jobs_sha256=sha(ROOT / 'configs/jobs_g12.json'), automatic_retry=False, started_unix=time.time())
    dump(out / 'config.json', row); dump(out / 'metadata.json', meta)
    monitor = dict(samples=[], gpu_shared=False); stop = threading.Event()

    def interrupt(*_):
        raise InterruptedError('Interrupted; output retained; no retry')
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    started = time.monotonic()
    thread = threading.Thread(target=gpu_monitor, args=(out / 'metadata.json', stop, monitor), daemon=True)
    thread.start()
    try:
        setup_torch(); torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(min(1., 24 * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
        task = row['task']; lf = loss_fn(task)
        train = data(task, row['train_split'])
        evaluation = data(task, row['evaluation_split'])
        if len(train) != row['N'] or len(evaluation) != row['evaluation_size']:
            raise RuntimeError('Data capacity changed')
        if args.check_mode == 'smoke':
            train, evaluation = train[:2], evaluation[:2]
        load_start = time.monotonic()
        net = model(row['seed']); net.eval()
        with torch.no_grad():
            initial = logits(net, evaluation[0], task).cpu()
        worker = build(net, row, lf)
        with torch.no_grad():
            plugged = logits(net, evaluation[0], task).cpu()
        if not torch.equal(initial, plugged):
            raise RuntimeError('Zero vocabulary delta changed the initial prediction')
        load_seconds = time.monotonic() - load_start
        streams = Streams()
        if streams.testing or len({id(streams.sample), id(streams.core), id(streams.tail)}) != 3:
            raise RuntimeError('Independent secure RNG required')
        meta.update(status='running', total_coordinates=worker.total_coordinates, core_coordinates=worker.core_coordinates,
                    tail_coordinates=worker.tail_size, parameter_coordinates=worker.parameter_coordinates,
                    actual_gpu=torch.cuda.get_device_name(0), model_loading_seconds=load_seconds,
                    train_data_sha256=sha(ROOT / relative_data(task, row['train_split'])),
                    evaluation_data_sha256=sha(ROOT / relative_data(task, row['evaluation_split'])),
                    peak_measurement_range='reset immediately before training; includes training and final evaluation')
        dump(out / 'metadata.json', meta); dump(out / 'manifest.json', worker.manifest())
        training_seconds = 0.; times = []
        torch.cuda.reset_peak_memory_stats()
        with (out / 'events.jsonl').open('x') as events:
            for step in range(1, steps + 1):
                tick = time.monotonic(); net.train()
                if args.check_mode == 'smoke':
                    indices = list(range(len(train))) if step == 1 else []
                else:
                    indices = torch.where(torch.rand(row['N'], generator=streams.sample) < row['q'])[0].tolist()
                worker.begin_step()
                for index in indices:
                    worker.accumulate(train[index], dropout_seed=row['seed'] * 10**9 + (step * 4 + 1) * 1024 + index)
                info = worker.finish_step(streams)
                if info['gaussian_events'] != 1 or info['divisor'] != row['divisor'] or worker.step_count != step:
                    raise RuntimeError('Logical/accountant clock mismatch')
                torch.cuda.synchronize(); duration = time.monotonic() - tick; training_seconds += duration; times.append(duration)
                meta.update(completed_updates=step, accountant_events=step, training_seconds=training_seconds,
                            mean_step_seconds=training_seconds / step, gpu_shared=monitor['gpu_shared'])
                events.write(json.dumps(dict(step=step, event='protected_update', step_seconds=duration, records=len(indices), **info)) + '\n')
                events.write(json.dumps(dict(step=step, event='accountant_commit', q=row['q'], sigma=row['sigma'],
                                             calibrated_horizon=row['steps'], public_only=meta['public_data_only'])) + '\n')
                events.flush(); dump(out / 'metadata.json', meta)
                if step % 25 == 0 or step == steps:
                    print(f"PROGRESS {row['run_id']} step={step}/{steps} mean_step_seconds={training_seconds / step:.3f}", flush=True)
        tick = time.monotonic()
        metrics_eval = evaluate(net, evaluation, task, out / f'evaluation_step_{steps:04d}.jsonl')
        torch.cuda.synchronize(); evaluation_seconds = time.monotonic() - tick
        generation, generation_seconds = None, 0.
        if row['generate'] and args.check_mode != 'smoke':
            tick = time.monotonic(); generation = generate_e2e(net, out / 'generations_test.jsonl')
            generation_seconds = time.monotonic() - tick
        worker.check_frozen()
        peak = torch.cuda.max_memory_allocated() / 2**30; reserved = torch.cuda.max_memory_reserved() / 2**30
        if reserved > 24:
            raise RuntimeError('24GiB process budget exceeded')
        state = {n: v for n, v in trainable_state(net).items() if n != 'transformer.wte.weight'}   # G12: Ew embedding matrix not saved
        torch.save(dict(trainable=state, run_id=row['run_id']), out / 'trainable.tmp'); (out / 'trainable.tmp').replace(out / 'trainable.pt')
        roundtrip = None
        if args.check_mode == 'smoke' and row['method'] != 'R1-Ew':
            net.eval()
            with torch.no_grad():
                expected = logits(net, evaluation[0], task).cpu()
            del net, worker; gc.collect(); torch.cuda.empty_cache()
            restored = model(row['seed']); rw = build(restored, row, lf)
            saved = torch.load(out / 'trainable.pt', map_location='cpu', weights_only=True)['trainable']
            current = dict(restored.named_parameters())
            if set(saved) != {n for n, p in current.items() if p.requires_grad}:
                raise RuntimeError('Trainable inventory differs on reload')
            with torch.no_grad():
                for n, v in saved.items():
                    current[n].copy_(v.to(current[n].device))
            restored.eval()
            with torch.no_grad():
                actual = logits(restored, evaluation[0], task).cpu()
            if not torch.equal(actual, expected):
                raise RuntimeError('Reload changed the final prediction')
            roundtrip = 0.
        stop.set(); thread.join(timeout=60)
        meta['confirmation_evaluated'] = row['evaluation_split'] == 'confirmation' and not check
        metrics = dict(status='complete', phase=18, run_id=row['run_id'], unit=row['unit'], task=task, method=row['method'],
                       stage=row['stage'], candidate=row['candidate'], core_candidate=row['core_candidate'],
                       tail_candidate=row['tail_candidate'], seed=row['seed'], steps=steps,
                       planned_horizon=row['steps'], final_evaluation=metrics_eval, generation=generation, generation_seconds=generation_seconds,
                       training_seconds=training_seconds,
                       evaluation_seconds=evaluation_seconds, model_loading_seconds=load_seconds,
                       total_seconds=time.monotonic() - started, peak_allocated_gib=peak, peak_reserved_gib=reserved,
                       total_coordinates=worker.total_coordinates if not args.check_mode == 'smoke' else meta['total_coordinates'],
                       tail_coordinates=meta['tail_coordinates'], gpu_shared=monitor['gpu_shared'],
                       trainable_sha256=sha(out / 'trainable.pt'), reload_check=roundtrip,
                       step_times=times if check else None)
        dump(out / 'gpu_monitor.json', monitor)
        dump(out / 'metrics.json', metrics)
        meta.update(status='complete', finished_unix=time.time(), wall_seconds=time.monotonic() - started,
                    gpu_shared=monitor['gpu_shared'])
        dump(out / 'metadata.json', meta); print('TRAIN_COMPLETE', row['run_id'], flush=True)
    except BaseException as e:
        stop.set()
        meta.update(status='interrupted' if isinstance(e, InterruptedError) else 'failed', error_type=type(e).__name__,
                    error=str(e), finished_unix=time.time(), gpu_shared=monitor['gpu_shared'])
        dump(out / 'metadata.json', meta); dump(out / 'gpu_monitor.json', monitor); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--run-id', required=True)
    p.add_argument('--check-mode', choices=['smoke', 'benchmark']); p.add_argument('--check-output')
    run(p.parse_args())
