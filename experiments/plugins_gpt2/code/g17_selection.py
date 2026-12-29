"""Shared G17 plugin-grid, public scoring and plan helpers."""
import json
import math
import re

RATIO = 3.16227766


def plugin_grid(center):
    return center / RATIO, center, center * RATIO


def choose_plugin(center, make_row, score, *, max_extensions=1):
    candidates = [make_row(rate) for rate in plugin_grid(center)]
    scores = [score(r) for r in candidates]
    if any(value is None for value in scores):
        return dict(status='pending'), []
    def best_index():
        return min(range(len(candidates)), key=lambda i: (scores[i], candidates[i]['tail_learning_rate']))

    for _ in range(max_extensions):
        best = best_index()
        low = best == 0
        if best not in (0, len(candidates) - 1):
            break
        best_rate = candidates[best]['tail_learning_rate']
        rate = best_rate / RATIO if low else best_rate * RATIO
        extension = make_row(rate)
        outcome = score(extension)
        if outcome is None:
            return dict(status='pending'), [extension]
        index = 0 if low else len(candidates)
        candidates.insert(index, extension)
        scores.insert(index, outcome)
    i = best_index()
    return dict(status='settled', row=candidates[i], at_boundary=i in (0, len(candidates) - 1),
                scores={r['run_id']: value for r, value in zip(candidates, scores)}), []


def public_score(path, row, kind, read_json, expected_records=256):
    """Rank a completed candidate using only its public_select predictions."""
    if not (path / 'metrics.json').is_file():
        return None
    if read_json(path / 'config.json') != row:
        raise ValueError(f'{path}: result config differs from candidate')
    with (path / 'evaluation_public_select.jsonl').open() as f:
        records = [json.loads(line) for line in f]
    if len(records) != expected_records or len({r['id'] for r in records}) != expected_records:
        raise ValueError(f'{path}: expected {expected_records} distinct public_select records')
    losses = [r['loss'] for r in records]
    if not all(math.isfinite(v) for v in losses):
        raise ValueError(f'{path}: non-finite public_select loss')
    if kind == 'classification':
        if any(r['prediction'] != max(range(len(r['logits'])), key=r['logits'].__getitem__) for r in records):
            raise ValueError(f'{path}: invalid public_select prediction')
        correct, total = sum(r['prediction'] == r['label'] for r in records), len(records)
    elif kind == 'causal_counts':
        correct, total = sum(r['correct'] for r in records), sum(r['tokens'] for r in records)
    else:
        if any(not r['targets'] or len(r['prediction']) != len(r['targets']) for r in records):
            raise ValueError(f'{path}: invalid public_select targets')
        correct = sum(sum(x == y for x, y in zip(r['prediction'], r['targets'])) for r in records)
        total = sum(len(r['targets']) for r in records)
    return -correct / total, math.fsum(losses) / len(records)


def save_plan(root, stage, rows, dump, *, prefix=''):
    if not rows:
        raise ValueError('Cannot write an empty plan')
    records = root / 'records'
    nums = [int(p.stem.rsplit('_', 1)[1]) for p in records.glob(f'{prefix}{stage}_plan_*.json')]
    path = records / f'{prefix}{stage}_plan_{max(nums, default=0) + 1}.json'
    dump(path, dict(stage=stage, rows=rows))
    print(path.relative_to(root))
    return path


def read_plan(root, arg, stages, read_json, check_run_id, *, prefix=''):
    path = (root / arg).resolve()
    kinds = '|'.join(stages)
    match = re.fullmatch(rf'{re.escape(prefix)}({kinds})_plan_\d+\.json', path.name)
    if path.parent != root / 'records' or match is None:
        raise ValueError(f'Invalid plan path: {arg}')
    plan = read_json(path)
    if plan['stage'] != match[1]:
        raise ValueError(f'{path}: stage differs from plan name')
    rows = plan['rows']
    stage = plan['stage']
    if not rows or len({r['run_id'] for r in rows}) != len(rows):
        raise ValueError(f'{path}: empty plan or repeated run IDs')
    for r in rows:
        rid = r['run_id']
        check_run_id(rid)
        if r['stage'] != stage or read_json(root / 'configs' / stage / f'{rid}.json') != r:
            raise ValueError(f'{rid}: config differs from plan')
    return stage, rows


def record_pids(path, record):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=1) + '\n')
    tmp.replace(path)
