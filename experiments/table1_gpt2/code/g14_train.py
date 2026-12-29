"""G14 single run.  python g14_train.py --config configs/<sub>/<run_id>.json
Row fields: run_id, task, method, stage ('public' | 'select' | 'formal' | 'smoke'), eps, sigma, N, q, T, max_steps, delta, C, seed,
init_seed, learning_rate, tail_learning_rate, p_lr_multiplier, tail_scale, geometry_dir, microbatch, eval_batch, train_split, eval_splits.
Stage 'public' trains on public_train (PMC selection, fully public); 'select' and 'formal' train on the private set.
Checks before any data file is opened:
  - every run id not starting with SMOKE_ must be a selection-stage (PMC 'public', SST2 / MNLI 'select') or 'formal' row equal to
    the row g14_spec generates for it (g14_spec.canonical), which fixes the training split, evaluation splits, N, q, T and sigma;
  - SMOKE_ runs (tests, rehearsals) may read public splits only and are the only runs that may set max_steps;
  - a run that reads a restricted split (private training set, PMC confirmation, GLUE dev) must be approved by the user with
    exactly this config: records/authorization_g14.json maps its run id to the sha256 of the full config (g14_spec.py authorize);
  - results/<run_id> must not exist yet.
Only the final step is evaluated."""
import argparse, json, os, time
import torch
from pathlib import Path
from g14_common import ROOT, PRIVACY, read_json, dump, tokenizer, check_run_id, config_sha, EVAL_SIZE
from g14_spec import canonical, sel_stage
from g14_data import load, label_ids, PUBLIC, RESTRICTED, public_splits
from g14_model import Gpt2DP
from g14_dp import Trainer, evaluate


def run(cfg):
    where = Path(cfg).resolve()   # read a config only from configs/<sub>/ (runs) or checks/ (tests), before anything else
    if not (where.parent.parent == ROOT / 'configs' or ROOT / 'checks' in where.parents):
        raise SystemExit(f'{cfg}: configs are read only from configs/<sub>/ or checks/')
    row = read_json(cfg); rid, task = row['run_id'], row['task']; p = PRIVACY[task]; check_run_id(rid)
    assert (row['N'], row['q'], row['T'], row['delta'], row['C'], row['sigma']) == (p['N'], p['q'], p['T'], p['delta'], p['C'], p['sigma'][row['eps']])   # privacy contract
    splits = {row['train_split'], *row['eval_splits']}; restricted = splits & RESTRICTED; smoke = rid.startswith('SMOKE_')
    if smoke:
        if row['train_split'] != 'public_train' or not splits <= set(PUBLIC):
            raise SystemExit(f'{rid}: a SMOKE_ run may read public splits only')
    elif row['stage'] not in (sel_stage(task), 'formal') or row != canonical(row) or row['max_steps'] is not None:
        raise SystemExit(f'{rid}: config differs from the row g14_spec generates for it')
    if restricted and read_json(ROOT / 'records/authorization_g14.json')['config_sha256'].get(rid) != config_sha(row):
        raise SystemExit(f'{rid}: reads {sorted(restricted)} without the user\'s approval of exactly this config in records/authorization_g14.json')
    if (ROOT / 'results' / rid).exists():   # before any data file is opened; mkdir(exist_ok=False) below still guards a race
        raise SystemExit(f'{rid}: results/{rid} already exists')
    private = row['train_split'] != 'public_train'
    train = load(task, row['train_split'])
    public = [r for s in public_splits(task) for r in load(task, s)]
    if private:   # privacy contract and data isolation: N of the accounting; no public record id or token sequence in the private set
        assert len(train) == row['N']
        assert not {r['id'] for r in public} & {r['id'] for r in train}
        assert not {tuple(r['input_ids']) for r in public} & {tuple(r['input_ids']) for r in train}
    eval_rows = {s: load(task, s) for s in row['eval_splits']}   # loaded before training: a wrong evaluation set stops the run now
    if any(len(v) != EVAL_SIZE[(task, s)] for s, v in eval_rows.items()):
        raise SystemExit(f'{rid}: evaluation set sizes { {s: len(v) for s, v in eval_rows.items()} } differ from EVAL_SIZE')
    out = ROOT / 'results' / rid; out.mkdir(parents=True, exist_ok=False); dump(out / 'config.json', row)
    labels = None if task == 'PMC' else label_ids(tokenizer(), task)
    model = Gpt2DP(row['method'], task, row, labels); tr = Trainer(model, row)
    meta = dict(run_id=rid, pid=os.getpid(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), coordinates=model.counts(), status='running'); dump(out / 'metadata.json', meta)
    T = row['T'] if row['max_steps'] is None else row['max_steps']; torch.cuda.reset_peak_memory_stats(); start = time.time(); sizes = []
    with open(out / 'events.jsonl', 'x') as ev:
        for step in range(1, T + 1):
            t0 = time.time(); idx = tr.sample(len(train)); info = tr.step([train[i] for i in idx]); torch.cuda.synchronize()
            sizes.append(len(idx)); ev.write(json.dumps(dict(step=step, seconds=time.time() - t0, **info)) + '\n'); ev.flush()
            ev.write(json.dumps(dict(event='accountant_commit', step=step, q=row['q'], sigma=row['sigma'])) + '\n')
    train_seconds = time.time() - start; evals = {}
    for split in row['eval_splits']:
        evals[split] = evaluate(model, eval_rows[split], row['eval_batch'], out / f'evaluation_{split}.jsonl')
    if row['method'] in ('lora', 'feps'):
        torch.save({k: v.cpu() for k, v in model.theta.items() if not k.startswith('T:') or k.endswith('.bias')}, out / 'small_parameters.pt')
    dump(out / 'metrics.json', dict(status='complete', run_id=rid, steps=T, accountant_events=T, training_seconds=train_seconds, mean_step_seconds=train_seconds / T,
                                    mean_batch=sum(sizes) / T, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, coordinates=model.counts(),
                                    evaluations=evals, total_seconds=time.time() - start))
    meta['status'] = 'complete'; dump(out / 'metadata.json', meta)
    print('DONE', rid, json.dumps(evals), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--config', required=True); x = a.parse_args()
    run(x.config)
