"""2026-11-19 copy for RoBERTa-large (G9 doc section 20): the only change is that the model follows row['model_name'].
G9 runner (notes/G9_完整训练集上的H32_SST2先行_20261115.md): DP training on the full training set of a task (data/g9/<task>/, built by
g9_prepare.py), reference arms F and H32 of the lr1 scheme, final evaluation on the official GLUE validation set.
This is formal training in the project's sense: a run starts only if records/authorization_20261115_G9_<task>.json lists its run id and
the hashes of the data lock and of the job list match. Protocol: Poisson sampling q, fixed divisor 256 (an engine constant; the update is
Adam-normalised, so the divisor does not change it), per-record clip <= C,
sigma*C Gaussian noise on every protected coordinate, secure random streams; (epsilon, delta) from records/accounting_G9_<task>_eps*.json.
Evaluation: public_select and explore_dev (public, for selection) and glue_dev, all at the final step only. No model checkpoints.
"""
import argparse, json, os, signal, time, traceback
from pathlib import Path
import torch
from settings import ROOT, read_json, dump, sha, setup_torch, model
from phase16_tasks import loss_fn, validate
from goal_engine import build
from phase24_evaluation import records
from phase20_safety import install
from fast_gpu import Fast
import fable_arms
from g7_fast_train import GroupStreams


def run(path):
    row = read_json(path); rid = row['run_id']; task = row['task']; install('g9_' + rid); setup_torch()
    auth = read_json(ROOT / row.get('authorization', f'records/authorization_20261115_G9_{task}.json')); lock = read_json(ROOT / f'data/g9/{task}/lock.json'); acc = read_json(ROOT / row['accounting_receipt_path'])   # 2026-11-16: supplement rows name their own record
    smoke = row['purpose'] == 'test'
    if not smoke and (rid not in auth['run_ids'] or sha(ROOT / f'data/g9/{task}/lock.json') != auth['data_lock_sha256'] or sha(ROOT / auth['job_file']) != auth['job_file_sha256']):
        raise PermissionError('Run is not covered by the G9 authorization record')
    assert row['train_split'] == 'private_full' and not row['public_data_only'] and row['method'] in ('F', 'H32') and not row.get('noise_off')
    assert (row['N'], row['q'], row['sigma'], row['delta']) == (acc['N'], acc['q'], acc['sigma'], acc['delta']) and row['N'] == lock['private_full']   # privacy contract
    assert smoke or row['steps'] == acc['logical_updates']
    out = ROOT / 'results/runs' / rid; out.mkdir(parents=True, exist_ok=False); dump(out / 'config.json', row)
    start = time.time(); meta = dict(status='initializing', run_id=rid, pid=os.getpid(), gpu_visible=os.environ['CUDA_VISIBLE_DEVICES'], started_unix=start, completed_updates=0, public_data_only=False)
    dump(out / 'metadata.json', meta)

    def interrupt(*_):
        raise InterruptedError('Explicit interruption; keep all outputs')
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    try:
        files = {s: ROOT / f'data/g9/{task}/roberta-base/{s}.json' for s in ('private_full', 'glue_dev')}
        for s, p in files.items():
            if sha(p) != lock['files'][p.name]:
                raise RuntimeError('G9 data changed ' + p.name)
        train = read_json(files['private_full']); dev = read_json(files['glue_dev'])
        for r in train + dev:
            validate(r, task)
        assert len(train) == row['N']
        evals = {s: records(task, s)[0] for s in ('public_select', 'explore_dev')}; evals['glue_dev'] = dev
        public_ids = {r['id'] for s in ('public_select', 'explore_dev') for r in evals[s]}; assert not public_ids & {r['id'] for r in train}   # data isolation
        assert row['model_name'] in ('roberta-base', 'roberta-large')
        net = model(row['seed'], model_name=row['model_name']); eng = build(net, dict(row, seed=row['projector_seed']), loss_fn(task)); fast = Fast(eng, task)
        arm = fable_arms.build(eng, fast, row); assert arm.name == 'ref'
        streams = GroupStreams(eng, torch.zeros(eng.mask.numel(), dtype=torch.bool, device=eng.mask.device)); assert not streams.testing
        meta.update(status='running', method=row['method'], core_coordinates=eng.core_coordinates, tail_coordinates=eng.tail_size, noise_coordinates=eng.mask.numel(), dp_guarantee=True,
                    epsilon_target=acc['epsilon_target'], epsilon_upper=acc['epsilon_upper'], delta=acc['delta'], sigma=row['sigma'], q=row['q'], N=row['N'], clip_C=row['C'])
        dump(out / 'metadata.json', meta); dump(out / 'manifest.json', eng.manifest())
        seconds = 0.; evaluations = {}; sizes = []; torch.cuda.reset_peak_memory_stats()
        with (out / 'events.jsonl').open('x') as events:
            for step in range(1, row['steps'] + 1):
                clock = time.monotonic(); idx = torch.where(torch.rand(row['N'], generator=streams.sample) < row['q'])[0].tolist()
                info, stats = fast.step([train[i] for i in idx], streams, row['seed'] * 10**9 + step * 4096, transform=arm.transform, post=arm.post)
                torch.cuda.synchronize(); duration = time.monotonic() - clock; seconds += duration; sizes.append(len(idx))
                cn = torch.tensor(stats['core_norms']) if idx else torch.zeros(1)
                events.write(json.dumps(dict(event='protected_update', step=step, records=len(idx), step_seconds=duration, mean_loss=sum(stats['loss']) / max(len(idx), 1),
                                             core_norm_median=float(cn.median()), clipped_share=float((cn >= row['C'] * .98).float().mean()), **info)) + '\n')
                events.write(json.dumps(dict(event='accountant_commit', step=step, q=row['q'], sigma=row['sigma'])) + '\n'); events.flush()
                if step % 20 == 0 or step == row['steps']:
                    meta.update(completed_updates=step, accountant_events=step, training_seconds=seconds, mean_step_seconds=seconds / step); dump(out / 'metadata.json', meta)
                    print('PROGRESS', rid, f'{step}/{row["steps"]}', f'mean_step={seconds / step:.3f}s', flush=True)
        step = row['steps']; evaluations[str(step)] = {}
        for split, rows in evals.items():
            name = f'evaluation_{step:04d}_{split}.jsonl'; metric = fast.evaluate(rows, out / name); metric.update(path=name, sha256=sha(out / name))
            evaluations[str(step)][split] = metric; print('EVALUATION', rid, step, split, metric['accuracy'], metric['loss'], flush=True)
        dump(out / 'evaluations.json', evaluations)
        eng.check_frozen(); torch.save(arm.state(), out / 'small_parameters.pt')
        metric = dict(status='complete', run_id=rid, steps=row['steps'], accountant_events=eng.step_count, training_seconds=seconds, mean_step_seconds=seconds / row['steps'], evaluations=evaluations,
                      total_seconds=time.time() - start, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, mean_batch=sum(sizes) / len(sizes), min_batch=min(sizes), max_batch=max(sizes),
                      secure_randomness=True, public_data_only=False, sigma=row['sigma'], dp_guarantee=True, epsilon_upper=acc['epsilon_upper'], delta=acc['delta'], arm=arm.describe())
        assert eng.step_count == row['steps']; dump(out / 'metrics.json', metric); meta.update(status='complete', finished_unix=time.time()); dump(out / 'metadata.json', meta)
        print('TRAIN_COMPLETE', rid, flush=True)
    except BaseException as error:
        meta.update(status='interrupted' if isinstance(error, InterruptedError) else 'failed', error_type=type(error).__name__, error=str(error), finished_unix=time.time())
        dump(out / 'metadata.json', meta); (out / 'failure_traceback.txt').write_text(traceback.format_exc()); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True); a = p.parse_args(); run(Path(a.config).resolve())
