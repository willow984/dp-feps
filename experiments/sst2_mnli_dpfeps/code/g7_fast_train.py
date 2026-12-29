"""G7 S-track copy of g6_fast_train.py. Additions (all public data):
  row['train_split'] may be public_basis (few-shot public trajectory runs);
  row['projector_seed'] fixes the rank-1 projectors independently of the run seed (subspaces transfer between runs);
  row['save_theta'] saves the flat protected vector at the start and end (g7_subspace.flat);
  row['trajectory'] saves every per-step update of the flat protected vector;
  row['subspace'] = {file, key, k, lr_mult}: training restricted to theta_prev + U c (g7_subspace.Subspace);
  row['train_groups'] = [groups]: per-record gradients of every other group are zeroed before clipping (with noise_off all these
  groups stay frozen: single-group sigma=0 diagnostic).
Metadata 'effective_noise' states which coordinates actually received Gaussian noise (sigma in the row is the nominal value).

G6 public runner on GPU with batched per-record gradients (fast_gpu.py) and diagnostic arms. Public data only.

Same protocol as goal_train.py (public_train -> public_select / explore_dev, Poisson q, fixed divisor, per-record clip <= C,
sigma*C Gaussian noise on every protected coordinate, secure random streams, empty batches included), except:
  row['fable'] = {'arm': ...}     lr1 mechanism arms (fable_arms.py: rw, rwx, gain, fixed)
  row['noise_off'] = [groups]     T5 NON-PRIVATE DIAGNOSTIC: Gaussian noise set to zero on these coordinate groups
                                  (linear, layernorm, head, label_bias, rank1_d, lr1_P, all). Such runs carry no DP guarantee.
No model checkpoints; small state (biases, A, lr1 d and P) only.
"""
import argparse, json, os, signal, time, traceback
from pathlib import Path
import torch
from settings import ROOT, read_json, dump, sha, setup_torch, model
from phase16_tasks import data, loss_fn
from goal_engine import build
from phase24_evaluation import records
from phase20_safety import install
from mechanism import Streams
from fast_gpu import Fast
import fable_arms
from g6_lowbias import LowBias
import g7_subspace

LINEAR = ('attention.self.query.bias', 'attention.self.key.bias', 'attention.self.value.bias', 'attention.output.dense.bias', 'intermediate.dense.bias', 'output.dense.bias')


def group_mask(eng, groups, vids):
    """Boolean mask over the protected coordinate vector for the named groups."""
    m = torch.zeros(eng.mask.numel(), dtype=torch.bool, device=eng.mask.device)
    for b in eng.carrier.blocks:
        n = b['name']; sl = slice(b['start'], b['end'])
        g = ('lr1_P' if b.get('lr1_p') else 'tail' if b['tail'] else 'rank1_d' if b['projected'] else 'label_bias' if n == 'lm_head.bias'
             else 'head' if n.startswith('lm_head.') else 'layernorm' if 'LayerNorm' in n else 'linear' if n.endswith(LINEAR) else None)
        assert g is not None, n
        if 'all' in groups or g in groups:
            if g == 'label_bias' and 'all' not in groups:
                m[b['start'] + torch.tensor(vids, device=m.device)] = True
            else:
                m[sl] = True
    return m


class GroupStreams(Streams):
    """Secure streams; noise for coordinates in `zero` (a mask over the full protected vector) is set to 0 (diagnostic only)."""
    def __init__(self, eng, zero):
        super().__init__(); self.eng = eng; self.zero = zero
    def noise(self, shape, device, std, tail=False):
        z = super().noise(shape, device, std, tail=tail)
        sel = self.zero[self.eng.mask] if tail else self.zero[~self.eng.mask]
        assert sel.numel() == z.numel(); z[sel] = 0
        return z


def run(path):
    row = read_json(path); rid = row['run_id']; install('fast_' + rid); setup_torch()
    assert row['public_data_only'] and row['train_split'] in ('public_train', 'public_basis') and set(row['evaluation_splits']) <= {'public_select', 'explore_dev'}
    out = ROOT / 'results/runs' / rid; out.mkdir(parents=True, exist_ok=False); dump(out / 'config.json', row)
    start = time.time(); meta = dict(status='initializing', run_id=rid, pid=os.getpid(), gpu_visible=os.environ['CUDA_VISIBLE_DEVICES'], started_unix=start, completed_updates=0, public_data_only=True)
    dump(out / 'metadata.json', meta)

    def interrupt(*_):
        raise InterruptedError('Explicit interruption; keep all outputs')
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    try:
        train = data(row['task'], 'roberta-base', row['train_split']); assert len(train) == row['N']
        evals = {s: records(row['task'], s)[0] for s in row['evaluation_splits']}
        net = model(row['seed'], model_name=row.get('model_name', 'roberta-base')); eng = build(net, dict(row, seed=row.get('projector_seed', row['seed'])), loss_fn(row['task'])); fast = Fast(eng, row['task'])
        arm = fable_arms.build(eng, fast, row); groups = row.get('noise_off') or []
        vids = train[0].get('verbalizer_ids') or []
        zero = group_mask(eng, groups, vids) if groups else torch.zeros(eng.mask.numel(), dtype=torch.bool, device=eng.mask.device)
        lb = None; transform, post = arm.transform, arm.post
        if row.get('lowbias'):   # T7 candidate: low-dimensional biases (g6_lowbias.py); a k-dimensional Gaussian mechanism on c
            cfg = row['lowbias']; assert arm.name == 'ref' and not groups
            U = torch.load(ROOT / cfg['file'], map_location='cpu', weights_only=True)[cfg['kind']][:, :int(cfg['k'])]
            assert sha(ROOT / cfg['file']) == cfg['file_sha256']
            lb = LowBias(eng, U, cfg['lr_mult']); zero = zero | lb.zero; transform = lb.transform
        if row.get('train_groups'):
            assert arm.name == 'ref' and not row.get('lowbias') and not row.get('subspace')
            keep = group_mask(eng, row['train_groups'], vids)
            def transform(raw, keep=keep):
                raw[:, ~keep] = 0
                return raw
        sub = None
        if row.get('subspace'):
            cfg = row['subspace']; assert arm.name == 'ref' and not lb and sha(ROOT / cfg['file']) == cfg['file_sha256']
            U = torch.load(ROOT / cfg['file'], map_location='cpu', weights_only=True)[cfg['key']][:, :int(cfg['k'])]
            sub = g7_subspace.Subspace(eng, U, cfg['lr_mult']); zero = zero | sub.zero; transform = sub.transform
        theta0 = g7_subspace.flat(eng) if (row.get('save_theta') or row.get('trajectory')) else None
        traj = [] if row.get('trajectory') else None; last = theta0
        streams = GroupStreams(eng, zero); assert not streams.testing
        meta.update(status='running', lowbias=row.get('lowbias'), lowbias_k=(lb.k if lb else None), subspace=row.get('subspace'), subspace_k=(sub.k if sub else None), core_coordinates=eng.core_coordinates, tail_coordinates=eng.tail_size, arm=arm.describe(), noise_off=groups, noise_off_coordinates=int(zero.sum()), dp_guarantee=not groups, noise_coordinates=int((~zero).sum()), train_groups=row.get('train_groups'),
                    effective_noise=('none (sigma = 0 on every coordinate)' if bool(zero.all()) else f'sigma*C on {int((~zero).sum())} coordinates'))
        dump(out / 'metadata.json', meta); dump(out / 'manifest.json', eng.manifest())
        seconds = 0.; evaluations = {}; torch.cuda.reset_peak_memory_stats()
        with (out / 'events.jsonl').open('x') as events:
            for step in range(1, row['steps'] + 1):
                clock = time.monotonic(); idx = torch.where(torch.rand(row['N'], generator=streams.sample) < row['q'])[0].tolist()
                arm.before(step)
                if lb: lb.before(step)
                if sub: sub.before(step)
                info, stats = fast.step([train[i] for i in idx], streams, row['seed'] * 10**9 + step * 4096, transform=transform, post=post)
                extra = arm.after(step)
                if lb: extra = dict(extra or {}, **lb.after(step))
                if sub: extra = dict(extra or {}, **sub.after(step))
                if traj is not None:
                    now = g7_subspace.flat(eng); traj.append((now - last).float().cpu()); last = now
                torch.cuda.synchronize(); duration = time.monotonic() - clock; seconds += duration
                cn = torch.tensor(stats['core_norms']) if idx else torch.zeros(1)
                events.write(json.dumps(dict(event='protected_update', step=step, records=len(idx), step_seconds=duration, mean_loss=sum(stats['loss']) / max(len(idx), 1),
                                             core_norm_median=float(cn.median()), **info, **(extra or {}))) + '\n')
                events.write(json.dumps(dict(event='accountant_commit', step=step, q=row['q'], sigma=row['sigma'], noise_off=groups, public_only=True)) + '\n'); events.flush()
                if step in row['evaluation_steps']:
                    evaluations[str(step)] = {}
                    for split, rows in evals.items():
                        name = f'evaluation_{step:04d}_{split}.jsonl'; metric = fast.evaluate(rows, out / name); metric.update(path=name, sha256=sha(out / name))
                        evaluations[str(step)][split] = metric; print('EVALUATION', rid, step, split, metric['accuracy'], metric['loss'], flush=True)
                    dump(out / 'evaluations.json', evaluations)
                if step % 50 == 0 or step == row['steps']:
                    meta.update(completed_updates=step, accountant_events=step, training_seconds=seconds, mean_step_seconds=seconds / step); dump(out / 'metadata.json', meta)
                    print('PROGRESS', rid, f'{step}/{row["steps"]}', f'mean_step={seconds / step:.3f}s', flush=True)
        eng.check_frozen(); torch.save(arm.state(), out / 'small_parameters.pt')
        if theta0 is not None:
            torch.save(dict(theta0=theta0.float().cpu(), thetaT=g7_subspace.flat(eng).float().cpu()), out / 'theta.pt')
        if traj is not None:
            torch.save(torch.stack(traj), out / 'trajectory.pt')
        metric = dict(status='complete', run_id=rid, steps=row['steps'], accountant_events=eng.step_count, training_seconds=seconds, mean_step_seconds=seconds / row['steps'], evaluations=evaluations,
                      total_seconds=time.time() - start, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                      secure_randomness=True, public_data_only=True, sigma=row['sigma'], noise_off=groups, dp_guarantee=not groups, arm=arm.describe(), lowbias=row.get('lowbias'))
        assert eng.step_count == row['steps']; dump(out / 'metrics.json', metric); meta.update(status='complete', finished_unix=time.time()); dump(out / 'metadata.json', meta)
        print('TRAIN_COMPLETE', rid, flush=True)
    except BaseException as error:
        meta.update(status='interrupted' if isinstance(error, InterruptedError) else 'failed', error_type=type(error).__name__, error=str(error), finished_unix=time.time())
        dump(out / 'metadata.json', meta); (out / 'failure_traceback.txt').write_text(traceback.format_exc()); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True); a = p.parse_args(); run(Path(a.config).resolve())
