"""GPT-2 single-run entry with hashed authorization for restricted configs."""
import argparse, json, os, signal, time
import torch
from pathlib import Path
from g14_common import ROOT, PRIVACY, read_json, dump, tokenizer, check_run_id, EVAL_SIZE, valid_commits
from g14_checkpoint import CHECKPOINT, PAUSED_EXIT, checkpoint_ready, restore_checkpoint, save_checkpoint, supports_pause
from g14_spec import approval_hashes, canonical, restricted, unapproved
from g14_data import load, label_ids, public_splits
from g14_model import Gpt2DP
from g14_dp import Trainer, evaluate


COUNTS = dict(adam=124439808, lora=294912, grape=41274624, feps=249632,
              adam_feps=85842464, lora_feps=294944, grape_feps=2677280)


def build(row):
    task = row['task']
    labels = None if task == 'PMC' else label_ids(tokenizer(), task)
    model = Gpt2DP(row['method'], task, row, labels)
    coordinates = model.counts()
    if sum(coordinates.values()) != COUNTS[row['method']]:
        raise SystemExit(f"STOP: GPT-2 {task} {row['method']} coordinate mismatch: {coordinates}")
    return model


def validate(row):
    rid, task = row['run_id'], row['task']
    p = PRIVACY[task]
    check_run_id(rid)
    assert (row['N'], row['q'], row['T'], row['delta'], row['C'], row['sigma']) == (
        p['N'], p['q'], p['T'], p['delta'], p['C'], p['sigma'][row['eps']])
    if row['stage'] == 'smoke':
        assert row['train_split'] == 'public_train' and row['eval_splits'] == ['public_select']
        standard = dict(canonical(row), run_id=rid, max_steps=row['max_steps'])
        if not rid.startswith('SMOKE_') or not 0 < row['max_steps'] <= row['T'] or row != standard:
            raise ValueError(f'{rid}: invalid smoke configuration')
    elif row != canonical(row) or row['max_steps'] is not None:
        raise ValueError(f'{rid}: config differs from the GPT-2 specification')


def run(cfg, *, resume=False):
    path = Path(cfg).resolve()
    if path.parent not in (ROOT / 'configs/select', ROOT / 'configs/formal', ROOT / 'configs/smoke'):
        raise ValueError(f'{cfg}: configs are read only from configs/select, configs/formal or configs/smoke')
    row = read_json(path)
    validate(row)
    rid, task = row['run_id'], row['task']
    if path.stem != rid or path.parent.name != row['stage']:
        raise ValueError(f'{path}: filename or stage disagrees with its row')
    if restricted(row) and unapproved([row], approval_hashes()):
        raise SystemExit(f'{rid}: restricted config has no user approval for this hash')
    out = ROOT / 'results' / rid
    T = row['T'] if row['max_steps'] is None else row['max_steps']
    snapshot, sizes = None, []
    previous_seconds = previous_peak = 0.
    if resume:
        if not checkpoint_ready(row, out) or read_json(out / 'config.json') != row:
            raise ValueError(f'{rid}: no paused checkpoint for this config')
        snapshot = torch.load(out / CHECKPOINT, map_location='cpu', weights_only=True)
        with (out / 'events.jsonl').open() as f:
            events = [json.loads(line) for line in f]
        step = snapshot['step']
        if not 0 <= step <= T or not valid_commits(row, events, step):
            raise ValueError(f'{rid}: checkpoint step differs from the privacy ledger')
        sizes = [e['records'] for e in events[::2]]
        previous_seconds, previous_peak = snapshot['training_seconds'], snapshot['peak_allocated_gib']
    elif out.exists():
        raise SystemExit(f'{rid}: results/{rid} already exists')

    pause_requested = False

    def request_pause(_signum, _frame):
        nonlocal pause_requested
        pause_requested = True

    if supports_pause(row):
        signal.signal(signal.SIGUSR1, request_pause)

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
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
        dump(out / 'config.json', row)
    model = build(row); tr = Trainer(model, row)
    if resume:
        restore_checkpoint(tr, snapshot)
        del snapshot
    meta = dict(run_id=rid, pid=os.getpid(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                coordinates=model.counts(), status='running', start_step=tr.steps_done)
    dump(out / 'metadata.json', meta)
    torch.cuda.reset_peak_memory_stats(); start = time.time()
    with (out / 'events.jsonl').open('a' if resume else 'x') as ev:
        for step in range(tr.steps_done + 1, T + 1):
            if pause_requested:
                break
            t0 = time.time(); idx = tr.sample(len(train)); info = tr.step([train[i] for i in idx]); torch.cuda.synchronize()
            sizes.append(len(idx)); ev.write(json.dumps(dict(step=step, seconds=time.time() - t0, **info)) + '\n')
            ev.write(json.dumps(dict(event='accountant_commit', step=step, q=row['q'], sigma=row['sigma'])) + '\n')
            ev.flush()
    train_seconds = previous_seconds + time.time() - start
    if pause_requested:
        save_checkpoint(out, tr, train_seconds, max(previous_peak, torch.cuda.max_memory_allocated() / 2**30))
        dump(out / 'metadata.json', dict(meta, status='paused', checkpoint_step=tr.steps_done))
        print('PAUSED', rid, f'at step {tr.steps_done}/{T}', flush=True)
        return PAUSED_EXIT
    evals = {}
    for split, records in eval_rows.items():
        path = out / f'evaluation_{split}.jsonl'
        evals[split] = evaluate(model, records, row['eval_batch'], path)
        with path.open() as f:
            predicted = [json.loads(line) for line in f]
        if task == 'PMC':
            actual = [(r['id'], r['tokens']) for r in predicted]
            expected = [(r['id'], len(r['input_ids']) - 1) for r in records]
        else:
            actual = [(r['id'], r['label']) for r in predicted]
            expected = [(r['id'], r['label']) for r in records]
        if actual != expected:
            raise ValueError(f'{rid}: evaluation record IDs or targets differ from {split}')
    if row['method'] in ('lora', 'feps'):
        torch.save({k: v.cpu() for k, v in model.theta.items() if not k.startswith('T:') or k.endswith('.bias')}, out / 'small_parameters.pt')
    dump(out / 'metrics.json', dict(status='complete', run_id=rid, steps=T, accountant_events=T, training_seconds=train_seconds, mean_step_seconds=train_seconds / T,
                                    mean_batch=sum(sizes) / T, peak_allocated_gib=max(previous_peak, torch.cuda.max_memory_allocated() / 2**30),
                                    coordinates=model.counts(), evaluations=evals, total_seconds=previous_seconds + time.time() - start))
    meta['status'] = 'complete'; dump(out / 'metadata.json', meta)
    print('DONE', rid, json.dumps(evals), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    raise SystemExit(run(args.config, resume=args.resume))
