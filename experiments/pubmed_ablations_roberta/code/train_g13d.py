"""One G13 job (2026-11-28, Claude; copied from train_phase23.py: G13 engine and job list, generic selection locks, non-private sigma = 0 rows).
Original docstring: One phase-23 job (derived from train_phase22.py; engine from phase23_engine) (SST-2 / MNLI / PubMed; RoBERTa-base, RoBERTa-large or BERT-base). Derived from train_phase21.py;
the MNLI mismatched auxiliary evaluation of train_phase19.py is restored; dispatch is by (task, model).

Changes: model/data/objective dispatched by model_name; only the vocabulary coefficients and biases are saved
(smoke tests save the full trainable state for the reload check); the GPU monitor separates this phase's own
concurrent jobs from foreign processes."""
import argparse, gc, json, os, signal, subprocess, threading, time
from pathlib import Path

import torch

from settings import ROOT, dump, read_json, setup_torch, sha
import phase22_models as M
from g13_engine import build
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
            foreign, own = [], []
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(',')]
                if len(parts) < 3 or parts[0] != uuid or int(parts[1]) == me:
                    continue
                pid = int(parts[1]); user = None
                try:
                    if str(ROOT) in Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='ignore'):
                        own.append(pid); continue
                except Exception:
                    pass
                try:
                    uid = [l for l in Path(f'/proc/{pid}/status').read_text().splitlines() if l.startswith('Uid:')][0].split()[1]
                    import pwd; user = pwd.getpwuid(int(uid)).pw_name
                except Exception:
                    pass
                foreign.append(dict(pid=pid, user=user, used_mib=parts[2]))
            stamp = dict(unix=time.time(), foreign=foreign, own_phase_concurrent=own)
            record['samples'].append(stamp)
            if foreign:
                record['gpu_shared'] = True
        except Exception as e:
            record['monitor_error'] = repr(e)
        if stop.wait(period):
            return


def run(args):
    check = args.check_mode is not None
    jobs = read_json(ROOT / 'configs/jobs_g13.json')['jobs'] + (read_json(ROOT / 'configs/jobs_g13b.json')['jobs'] if (ROOT / 'configs/jobs_g13b.json').exists() else []) + (read_json(ROOT / 'configs/jobs_g13c.json')['jobs'] if (ROOT / 'configs/jobs_g13c.json').exists() else []) + read_json(ROOT / 'configs/jobs_g13d.json')['jobs']   # g13d: 2026-12-02, copy of train_g13.py with jobs_g13d added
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
        for ref, field in row['locks']:
            lock = read_json(ROOT / ref)
            if lock['selected'] != row[field] or not lock['selection_did_not_access_confirmation']:
                raise RuntimeError('Job is not the locked public selection ' + ref)
    out.mkdir(parents=True, exist_ok=False)
    if row['nonprivate']:
        assert row['sigma'] == 0 and row['accounting_receipt_path'] is None and row['epsilon_upper'] is None   # non-private reference: no DP claim
    else:
        accounting = read_json(ROOT / row['accounting_receipt_path'])
        assert accounting['status'] == 'passed' and accounting['sigma'] == row['sigma'] and accounting['logical_updates'] == row['steps'] and \
            (accounting['q'], accounting['N'], accounting['C'], accounting['delta']) == (row['q'], row['N'], row['C'], row['delta'])   # privacy parameters = accounting
    meta = dict(status='initializing', phase='G13', arm=row['arm'], route=row['route'], nonprivate=row['nonprivate'], run_id=row['run_id'], unit=row['unit'], task=row['task'],
                model_name=row['model_name'], method=row['method'], k=row['k'], r=row['r'], stage=row['stage'], candidate=row['candidate'],
                seed=row['seed'], check_mode=args.check_mode, requested_updates=steps, completed_updates=0,
                accountant_events=0, planned_horizon=row['steps'], sigma=row['sigma'], q=row['q'], N=row['N'],
                C=row['C'], delta=row['delta'], divisor=row['divisor'], epsilon_upper=row['epsilon_upper'],
                learning_rate=row['learning_rate'], tail_learning_rate=row['tail_learning_rate'],
                tail_scale=row['tail_scale'], locks=row['locks'],
                train_split=row['train_split'], evaluation_split=row['evaluation_split'],
                public_data_only=check or row['stage'] == 'public', confirmation_evaluated=False,
                secure_randomness=True, from_original_pretrained=True, raw_gradients_saved=False,
                sample_indices_saved=False, pid=os.getpid(), gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
                jobs_sha256=sha(ROOT / 'configs/jobs_g13.json'), automatic_retry=False, started_unix=time.time())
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
        task = row['task']; name = row['model_name']; lf = M.loss_fn(task, name)
        train = M.data(task, name, row['train_split'])
        evaluation = M.data(task, name, row['evaluation_split'])
        auxiliary = M.data(task, name, row['auxiliary_split']) if row['auxiliary_split'] else None
        if auxiliary is not None and len(auxiliary) != 1500:
            raise RuntimeError('Auxiliary capacity changed')
        if len(train) != row['N'] or len(evaluation) != row['evaluation_size']:
            raise RuntimeError('Data capacity changed')
        if args.check_mode == 'smoke':
            train, evaluation = train[:2], evaluation[:2]
            auxiliary = auxiliary[:2] if auxiliary is not None else None
        load_start = time.monotonic()
        net = M.load(name, row['seed']); net.eval()
        with torch.no_grad():
            initial = M.logits(task, name, net, evaluation[0]).cpu()
        worker = build(net, row, lf)
        with torch.no_grad():
            plugged = M.logits(task, name, net, evaluation[0]).cpu()
        if not torch.equal(initial, plugged):
            raise RuntimeError('Zero vocabulary delta changed the initial prediction')
        load_seconds = time.monotonic() - load_start
        streams = Streams()
        if streams.testing or len({id(streams.sample), id(streams.core), id(streams.tail)}) != 3:
            raise RuntimeError('Independent secure RNG required')
        meta.update(status='running', total_coordinates=worker.total_coordinates, core_coordinates=worker.core_coordinates,
                    tail_coordinates=worker.tail_size, parameter_coordinates=worker.parameter_coordinates,
                    actual_gpu=torch.cuda.get_device_name(0), model_loading_seconds=load_seconds,
                    train_data_sha256=sha(ROOT / M.relative_data(task, name, row['train_split'])),
                    evaluation_data_sha256=sha(ROOT / M.relative_data(task, name, row['evaluation_split'])),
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
        metrics_eval = M.evaluate(task, name, net, evaluation, out / f'evaluation_step_{steps:04d}.jsonl')
        metrics_aux = M.evaluate(task, name, net, auxiliary, out / f'auxiliary_mismatched_step_{steps:04d}.jsonl') if auxiliary is not None else None
        torch.cuda.synchronize(); evaluation_seconds = time.monotonic() - tick
        worker.check_frozen()
        peak = torch.cuda.max_memory_allocated() / 2**30; reserved = torch.cuda.max_memory_reserved() / 2**30
        if reserved > 24:
            raise RuntimeError('24GiB process budget exceeded')
        state = worker.trainable_state() if args.check_mode == 'smoke' else worker.small_state()
        torch.save(dict(trainable=state, run_id=row['run_id']), out / 'trainable.tmp'); (out / 'trainable.tmp').replace(out / 'trainable.pt')
        roundtrip = None
        if args.check_mode == 'smoke':
            net.eval()
            with torch.no_grad():
                expected = M.logits(task, name, net, evaluation[0]).cpu()
            del net, worker; gc.collect(); torch.cuda.empty_cache()
            restored = M.load(name, row['seed']); rw = build(restored, row, lf)
            saved = torch.load(out / 'trainable.pt', map_location='cpu', weights_only=True)['trainable']
            current = dict(restored.named_parameters())
            if set(saved) != {n for n, p in current.items() if p.requires_grad}:
                raise RuntimeError('Trainable inventory differs on reload')
            with torch.no_grad():
                for n, v in saved.items():
                    current[n].copy_(v.to(current[n].device))
            rw.carrier.refresh_frozen_versions(); restored.eval()
            with torch.no_grad():
                actual = M.logits(task, name, restored, evaluation[0]).cpu()
            if not torch.equal(actual, expected):
                raise RuntimeError('Reload changed the final prediction')
            roundtrip = 0.
        stop.set(); thread.join(timeout=60)
        meta['confirmation_evaluated'] = row['evaluation_split'] == 'confirmation' and not check
        metrics = dict(status='complete', phase='G13', arm=row['arm'], route=row['route'], nonprivate=row['nonprivate'], run_id=row['run_id'], unit=row['unit'], task=task, method=row['method'], k=row['k'], r=row['r'],
                       stage=row['stage'], candidate=row['candidate'], seed=row['seed'], steps=steps,
                       planned_horizon=row['steps'], final_evaluation=metrics_eval, auxiliary_evaluation=metrics_aux, training_seconds=training_seconds,
                       evaluation_seconds=evaluation_seconds, model_loading_seconds=load_seconds,
                       total_seconds=time.monotonic() - started, peak_allocated_gib=peak, peak_reserved_gib=reserved,
                       total_coordinates=worker.total_coordinates if not args.check_mode == 'smoke' else meta['total_coordinates'],
                       tail_coordinates=meta['tail_coordinates'], gpu_shared=monitor['gpu_shared'],
                       trainable_sha256=sha(out / 'trainable.pt'), saved_state='full trainable (smoke)' if args.check_mode == 'smoke' else 'vocabulary coefficients and biases only', reload_check=roundtrip,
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
