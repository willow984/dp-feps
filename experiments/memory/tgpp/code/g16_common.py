"""G16 public 3GPP paths and the G14 PubMed privacy contract."""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = {'rb': 'roberta-base', 'gpt2': 'gpt2', 'rl': 'roberta-large'}
CORE_METHODS = ('adam', 'lora', 'grape', 'feps')
PLUGINS = ('adam_feps', 'lora_feps', 'grape_feps')
METHODS = CORE_METHODS + ('frozen',) + PLUGINS

SPLITS = {'public_basis': 64, 'public_train': 1024, 'public_select': 256, 'explore_dev': 1024}
EOS = 50256
BETAS = (.9 ** 4, .999 ** 4)
PRIVACY = dict(N=1024, q=.25, T=256, delta=1e-5, C=.5,
               sigma={1: 15.021154046058655, 3: 5.692702765576543, 8: 2.5442207491604103})

if not __debug__:
    raise SystemExit('Privacy checks require Python without -O')


def read_json(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + '\n')


def model_path(model):
    return ROOT / 'materials/models' / MODEL_NAMES[model]


def data_path(model):
    return ROOT / 'data/TGPP' / MODEL_NAMES['rb' if model == 'rl' else model]


def geometry_path(model):
    return ROOT / 'data/TGPP' / MODEL_NAMES[model] / 'geometry'


def check_run_id(rid):
    if not re.fullmatch(r'(G17|SMOKE)_[A-Za-z0-9_.+-]+', rid):
        raise ValueError(f'Invalid run ID: {rid!r}')


def result_ok(row, results=ROOT / 'results'):
    """G14 completion checks plus a recomputation from token predictions."""
    directory = results / row['run_id']
    splits = row['eval_splits']
    files = ['config.json', 'events.jsonl', 'metrics.json', *[f'evaluation_{s}.jsonl' for s in splits]]
    if not all((directory / f).is_file() for f in files) or read_json(directory / 'config.json') != row:
        return False
    m = read_json(directory / 'metrics.json')
    steps = row['T'] if row['max_steps'] is None else row['max_steps']
    if m['status'] != 'complete' or m['run_id'] != row['run_id'] or not m['steps'] == m['accountant_events'] == steps:
        return False
    with (directory / 'events.jsonl').open() as f:
        events = [json.loads(line) for line in f]
    if len(events) != 2 * steps or set(m['evaluations']) != set(splits):
        return False
    for i, (step, commit) in enumerate(zip(events[::2], events[1::2]), 1):
        if 'event' in step or step['step'] != i or step['gaussian_events'] != 1:
            return False
        if commit != dict(event='accountant_commit', step=i, q=row['q'], sigma=row['sigma']):
            return False
    for split in splits:
        with (directory / f'evaluation_{split}.jsonl').open() as f:
            records = [json.loads(line) for line in f]
        n = len(records)
        if n != SPLITS[split] or len({r['id'] for r in records}) != n:
            return False
        correct, tokens = 0, 0
        for r in records:
            expected = 127 if row['model'] == 'gpt2' else 19
            if len(r['prediction']) != len(r['targets']) or len(r['targets']) != expected or not math.isfinite(r['loss']):
                return False
            correct += sum(a == b for a, b in zip(r['prediction'], r['targets']))
            tokens += len(r['targets'])
        e = m['evaluations'][split]
        required = ('documents', 'target_tokens', 'token_accuracy', 'document_mean_loss')
        if any(k not in e or not math.isfinite(e[k]) for k in required):
            return False
        if (e['documents'], e['target_tokens']) != (n, tokens):
            return False
        if abs(e['token_accuracy'] - correct / tokens) > 1e-12:
            return False
        if abs(e['document_mean_loss'] - math.fsum(r['loss'] for r in records) / n) > 1e-9:
            return False
    return True
