"""G25 GPT-2 PubMed selection and formal runs. --two-steps uses a separate result ID."""
import argparse, json, os, time
import torch
from g14_common import ROOT, PRIVACY, read_json, dump, check_run_id, EVAL_SIZE, config_sha
from g14_spec import canonical
from g14_data import load, public_splits, RESTRICTED
from g14_model import Gpt2DP
from g14_dp import Trainer, evaluate


def validate(cfg, two_steps=False):
    return validate_row(read_json(cfg), two_steps)


def validate_row(row, two_steps):
    p = PRIVACY['PMC']
    check_run_id(row['run_id'])
    assert (row['N'], row['q'], row['T'], row['delta'], row['C'], row['sigma']) == (
        p['N'], p['q'], p['T'], p['delta'], p['C'], p['sigma'][row['eps'] if row['stage'] == 'formal' else 3])
    if row != canonical(row) or (two_steps and row['stage'] == 'formal'):
        raise ValueError(f"{row['run_id']}: inconsistent G25 config or formal two-step run")
    if two_steps:
        row.update(max_steps=2, run_id=row['run_id'] + '_2steps')
    return row


def run(cfg, two_steps=False):
    row = read_json(cfg)
    if {row['train_split'], *row['eval_splits']} & RESTRICTED:
        approved = read_json(ROOT / 'records/authorization_g25.json')['config_sha256']
        if approved.get(row['run_id']) != config_sha(row):
            raise SystemExit(f"{row['run_id']}: G25 authorization missing or mismatched")
    row = validate_row(row, two_steps)
    rid, task = row['run_id'], row['task']
    train = load(task, row['train_split'])
    assert len(train) == row['N']
    if row['stage'] == 'formal':
        public = [r for split in public_splits(task) for r in load(task, split)]
        assert (not {r['id'] for r in train} & {r['id'] for r in public}
                and not {tuple(r['input_ids']) for r in train} & {tuple(r['input_ids']) for r in public})
    eval_rows = {s: load(task, s) for s in row['eval_splits']}   # loaded before training: a wrong evaluation set stops the run now
    if any(len(v) != EVAL_SIZE[(task, s)] for s, v in eval_rows.items()):
        raise SystemExit(f'{rid}: evaluation set sizes { {s: len(v) for s, v in eval_rows.items()} } differ from EVAL_SIZE')
    out = ROOT / 'results' / rid; out.mkdir(parents=True, exist_ok=False); dump(out / 'config.json', row)
    model = Gpt2DP(row['method'], task, row); tr = Trainer(model, row)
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
    a = argparse.ArgumentParser()
    a.add_argument('--config', required=True)
    a.add_argument('--two-steps', action='store_true')
    x = a.parse_args()
    run(x.config, x.two_steps)
