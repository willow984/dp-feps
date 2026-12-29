"""G14 job rows and learning-rate selection (rule written before any result; design doc section 4).
  python g14_spec.py select-rows     -> configs/select/*.json   stage 1 of selection: eps = 3, seed 13, every grid point
  python g14_spec.py choose          -> records/selection_g14.json + configs/select/* for one-step extensions and the FEPS stage 2
                                        (run again after those finish; it writes the final choice when every group is resolved)
  python g14_spec.py extend T M lr.. -> configs/select/*.json   extra learning rates for one group, beyond the automatic one-step
                                        extension (added by hand with the user's approval, e.g. extend MNLI grape 0.0024 0.0048)
  python g14_spec.py formal-rows G.. -> configs/formal/*.json   FORMAL_SEEDS x eps 1, 3, 8 at the chosen rates, for the named groups
                                        (e.g. PMC:adam SST2:feps) or 'settled' (every settled group); the selection is recomputed
                                        from the results, never read from the saved record
  python g14_spec.py authorize PLAN W -> records/authorization_g14.json   adds the sha256 of every row of the formal plan PLAN
                                        (checked against configs/formal), with the user's words W and the time (only after approval)
Selection: PMC trains on public_train (1,024 public documents) and scores public_select (256); SST2 / MNLI train on the private set
(as the RoBERTa full-data rows; the selection cost is not counted in epsilon, as in Li et al. 2022) and score public_select only.
Score = accuracy on public_select (PMC: token accuracy), ties -> mean CE (PMC: document-mean CE), then the smaller rate.
(Changed 2026-12-04 after stage 1, user's decision: the table reports accuracy, and on GPT-2 the label-word CE is dominated by a
few confident errors. Stage 1 was first resolved by CE; records/selection_g14.json now follows this rule.) Only a result whose config equals the current row
and which ran all T steps is scored. For SST2 / MNLI choose also records per-class recall and prediction shares on public_select
of every candidate (the pretrained model predicts " great" 99% / never " Maybe"); they are reviewed with the user before formal rows.
Candidates of a group = the 4 grid points + every other select config of that group at the base FEPS settings (automatic or added
by `extend`). A choice at a grid end adds one point beyond it (x2 or /2) automatically, once; if the choice is the smallest or the
largest rate tried, it is flagged boundary_unresolved and formal-rows refuses it until the user decides (decide()); a FEPS group
then gets no stage 2 until its block rate is settled. FEPS stage 2 ties (equal accuracy and CE) keep the base setting, then the
order vocabulary x1, x10, other p multiplier.
eps = 1 and 8 reuse the eps = 3 rates. Formal runs use FORMAL_SEEDS (2 seeds since 2026-12-05, user's decision; SEEDS keeps the
order in which more seeds are added).
MNLI DP-Adam is not run by default (about 19 hours per run, 19 runs); the table keeps "—" there.
"""
import json, math, re, sys
from g14_common import ROOT, SOURCE, PRIVACY, METHODS, TASKS, read_json, dump, result_ok, config_sha, check_run_id

SEEDS = (13, 42, 2026, 7, 1234)
FORMAL_SEEDS = SEEDS[:2]                                # 2026-12-05: 2 seeds per cell; more only when the user asks
GRID = {'adam': [5e-5, 1e-4, 2e-4, 4e-4], 'lora': [2.5e-4, 5e-4, 1e-3, 2e-3], 'grape': [7.5e-5, 1.5e-4, 3e-4, 6e-4], 'feps': [2.5e-4, 5e-4, 1e-3, 2e-3]}
P_MULT = {'PMC': 1., 'SST2': 1., 'MNLI': 4.}           # rank-1 p learning-rate multiplier of the RoBERTa rows; stage 2 tries the other value
TAIL_RATIO = 3.16227766                                # vocabulary rate = 3.16 x block rate (RoBERTa rows); stage 2 tries x1 and x10
SCALE = {'PMC': .00392256621913767}                    # G12 public scale; SST2 / MNLI from data/<task>/geometry/metadata.json
MICRO = {('PMC', 'adam'): 4, ('PMC', 'grape'): 4, ('PMC', 'lora'): 8, ('PMC', 'feps'): 8}
EVAL = {'PMC': 16, 'SST2': 128, 'MNLI': 64}
SKIP = {('MNLI', 'adam')}


def scale(task):
    return read_json(SOURCE / f'data/{task}/geometry/metadata.json')['scale']


def row(task, method, stage, eps, seed, lr, tail_ratio=TAIL_RATIO, p_mult=None):
    p = PRIVACY[task]; feps = method == 'feps'; pm = P_MULT[task] if p_mult is None else p_mult
    tag = f'_t{tail_ratio:g}_p{pm:g}' if feps else ''
    public = stage == 'public'
    train = 'public_train' if public else ('private_train' if task == 'PMC' else 'private_full')
    evals = (['public_select'] if public else ['confirmation']) if task == 'PMC' else (['public_select', 'explore_dev', 'glue_dev'] if stage == 'formal' else ['public_select'])
    return dict(run_id=f'G14_{task}_{method}_{stage}_e{eps}_lr{lr:g}{tag}_R{seed}', task=task, method=method, stage=stage, eps=eps,
                sigma=p['sigma'][eps], N=p['N'], q=p['q'], T=p['T'], max_steps=None, delta=p['delta'], C=p['C'], seed=seed, init_seed=seed,
                learning_rate=lr, tail_learning_rate=lr * tail_ratio if feps else None, tail_ratio=tail_ratio if feps else None,
                p_lr_multiplier=pm if feps else None, tail_scale=scale(task) if feps else None,
                geometry_dir=f'data/{task}/geometry' if feps else None, microbatch=MICRO.get((task, method), 16 if method == 'adam' else 32),
                eval_batch=EVAL[task], train_split=train, eval_splits=evals)


def public_row(candidate, seed, learning_rate, tail_scale, tail_learning_rate):
    r = row('PMC', 'feps', 'public', 3, seed, learning_rate, tail_learning_rate / learning_rate, 1.)
    rid = f'G25_{candidate}_PMC_feps_lr{learning_rate}_s{tail_scale}_tlr{tail_learning_rate}_R{seed}'
    r.update(run_id=rid, candidate=candidate, tail_scale=tail_scale, tail_learning_rate=tail_learning_rate)
    return r


def formal_row(eps, seed):
    r = row('PMC', 'feps', 'formal', eps, seed, 2.5e-4, tail_ratio=1., p_mult=1.)
    r['tail_scale'] = 1.
    r['run_id'] = f'G25_G3_PMC_feps_formal_e{eps}_lr0.00025_s1_tlr0.00025_R{seed}'
    return r


def canonical(r):
    if r['stage'] == 'formal':
        return formal_row(r['eps'], r['seed'])
    return public_row(r['candidate'], r['seed'], r['learning_rate'], r['tail_scale'], r['tail_learning_rate'])


def sel_stage(task):
    return 'public' if task == 'PMC' else 'select'


def write(rows, sub):
    d = ROOT / 'configs' / sub; d.mkdir(parents=True, exist_ok=True); n = 0
    for r in rows:
        f = d / f'{r["run_id"]}.json'
        if f.exists():
            if read_json(f) != r:
                raise RuntimeError(f'{f} exists with a different row')
        else:
            dump(f, r); n += 1
    print(sub, n, 'new rows')


def select_rows():
    write([row(t, m, sel_stage(t), 3, 13, lr) for t in TASKS for m in METHODS if (t, m) not in SKIP for lr in GRID[m]], 'select')


def score(r):
    """(-accuracy, CE) on public_select of a complete run of row r (smaller is better), or None if it has not finished."""
    if not (ROOT / 'results' / r['run_id'] / 'metrics.json').exists():
        return None
    if not result_ok(r):
        raise RuntimeError(f'{r["run_id"]}: result does not match the current row, missed steps or has a non-finite metric')
    e = read_json(ROOT / 'results' / r['run_id'] / 'metrics.json')['evaluations']['public_select']
    return (-e['token_accuracy'], e['document_mean_loss']) if r['task'] == 'PMC' else (-e['accuracy'], e['loss'])


def recall(r):
    """Classification: per-class recall and prediction shares on public_select (checked with the user before formal rows)."""
    rec = [json.loads(x) for x in (ROOT / 'results' / r['run_id'] / 'evaluation_public_select.jsonl').open()]; k = len(rec[0]['logits'])
    return dict(recall=[round(sum(x['prediction'] == c for x in rec if x['label'] == c) / sum(x['label'] == c for x in rec), 4) for c in range(k)],
                prediction_share=[round(sum(x['prediction'] == c for x in rec) / len(rec), 4) for c in range(k)])


def decide(grid, scores):
    """grid: the 4 grid rates; scores: {rate: (-accuracy, CE)} for every rate tried (grid + extensions), all finished.
    Returns ('extend', rate) when the best rate is a grid end whose one-step neighbour (x2 / /2) has not been tried, else
    ('chosen', rate, boundary_unresolved) with boundary_unresolved = the best rate is the smallest or the largest rate tried."""
    best = min(scores, key=lambda lr: (scores[lr], lr))
    lo, hi = grid[0] / 2, grid[-1] * 2
    if best == grid[0] and lo not in scores:
        return ('extend', lo)
    if best == grid[-1] and hi not in scores:
        return ('extend', hi)
    return ('chosen', best, best in (min(scores), max(scores)))


def tried_rates(t, m):
    """Learning rates of the select configs of group (t, m) at the base FEPS settings (grid, automatic and manual extensions).
    Every select config of the group must be one of this spec's selection rows (eps 3, seed 13, its task's selection stage);
    any other file stops the selection with its name."""
    out = set()
    for f in (ROOT / 'configs/select').glob(f'G14_{t}_{m}_*.json'):
        r = read_json(f)
        if not (r['task'] == t and r['method'] == m and r['stage'] == sel_stage(t) and r['eps'] == 3 and r['seed'] == 13
                and r == canonical(r) and f.stem == r['run_id']):
            raise RuntimeError(f'{f}: not a selection row of {t}:{m}')
        if m != 'feps' or (r['tail_ratio'] == TAIL_RATIO and r['p_lr_multiplier'] == P_MULT[t]):
            out.add(r['learning_rate'])
    return out


def extend():
    t, m, lrs = sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4:]]
    write([row(t, m, sel_stage(t), 3, 13, lr) for lr in lrs], 'select')


def resolve(t, m, score_fn, tried):
    """One group. score_fn(row) -> score or None (not finished); tried = learning rates tried at the base settings.
    Returns ('pending', new_rows) or ('settled' | 'unresolved', record, new_rows)."""
    grid = sorted(GRID[m]); cand = {lr: row(t, m, sel_stage(t), 3, 13, lr) for lr in sorted(set(grid) | tried)}
    sc = {lr: score_fn(r) for lr, r in cand.items()}
    if any(v is None for v in sc.values()):
        return ('pending', [])
    d = decide(grid, sc)
    if d[0] == 'extend':
        return ('pending', [row(t, m, sel_stage(t), 3, 13, d[1])])
    best = d[1]; res = dict(learning_rate=best, boundary_unresolved=d[2], scores={f'{k:g}': v for k, v in sc.items()})
    if d[2]:   # block rate not settled: no FEPS stage 2 yet, the user decides first
        return ('unresolved', res, [])
    if m == 'feps':   # stage 2 at the settled block rate: vocabulary x1 and x10, and the other p multiplier
        other = 4. if P_MULT[t] == 1. else 1.
        s2 = {('t3.16', P_MULT[t]): cand[best]} | {k: row(t, m, sel_stage(t), 3, 13, best, *k) for k in ((1., P_MULT[t]), (10., P_MULT[t]), (TAIL_RATIO, other))}
        sc2 = {k: score_fn(r) for k, r in s2.items()}
        if any(v is None for v in sc2.values()):
            return ('pending', [r for k, r in s2.items() if k[0] != 't3.16' and sc2[k] is None])
        k2 = min(sc2, key=lambda k: sc2[k])   # dict order breaks exact ties: base setting first
        res.update(tail_ratio=TAIL_RATIO if k2[0] == 't3.16' else k2[0], p_lr_multiplier=k2[1], stage2_scores={f'{k[0]}_{k[1]:g}': v for k, v in sc2.items()},
                   stage2_rows={f'{k[0]}_{k[1]:g}': r['run_id'] for k, r in s2.items()})
    res['candidate_rows'] = {f'{k:g}': r['run_id'] for k, r in cand.items()}
    return ('settled', res, [])


def compute_selection():
    """Recompute every group from the results on disk. Returns (groups {key: record with 'status'}, new select rows)."""
    groups, new = {}, []
    for t in TASKS:
        for m in METHODS:
            if (t, m) in SKIP:
                continue
            out = resolve(t, m, score, tried_rates(t, m))
            if out[0] == 'pending':
                new += out[1]; groups[f'{t}:{m}'] = dict(status='pending'); continue
            res = dict(out[1], status=out[0])
            if t != 'PMC':
                res['recall'] = {k: recall(dict(run_id=rid)) for k, rid in res.get('candidate_rows', {}).items()}
            groups[f'{t}:{m}'] = res
    return groups, new


def choose():
    groups, new = compute_selection()
    write(new, 'select')
    dump(ROOT / 'records/selection_g14.json', dict(complete=all(g['status'] == 'settled' for g in groups.values()), groups=groups, rule=__doc__))
    print({k: g['status'] for k, g in groups.items()})


def formal_rows():
    """Formal configs for the named groups (or 'settled'), from a fresh recomputation of the selection. A group that is pending,
    boundary-unresolved or (FEPS) without a finished stage 2 is refused by name."""
    groups, _ = compute_selection()
    names = [k for k, g in groups.items() if g['status'] == 'settled'] if sys.argv[2:] == ['settled'] else sys.argv[2:]
    bad = {k: groups.get(k, dict(status='unknown group'))['status'] for k in names if groups.get(k, {}).get('status') != 'settled'}
    if bad or not names:
        raise SystemExit(f'cannot make formal rows: {bad or "no group named"}')
    rows = formal_list({k: groups[k] for k in names})
    write(rows, 'formal')
    dump(ROOT / 'records' / f'formal_plan_{len(list((ROOT / "records").glob("formal_plan_*.json"))) + 1}.json',
         dict(groups={k: groups[k] for k in names}, run_ids=[r['run_id'] for r in rows]))


def formal_list(groups):
    """Formal rows of the given settled groups: eps 1, 3, 8 x FORMAL_SEEDS at the chosen rates."""
    rows = []
    for key, s in groups.items():
        t, m = key.split(':')
        for eps in (1, 3, 8):
            for seed in FORMAL_SEEDS:
                rows.append(row(t, m, 'formal', eps, seed, s['learning_rate'], s.get('tail_ratio', TAIL_RATIO), s.get('p_lr_multiplier')))
    return rows


def unapproved(rows):
    """Run ids of rows that read a restricted split without the user's approval of exactly that config (queue start check)."""
    from g14_data import RESTRICTED
    approved = read_json(ROOT / 'records/authorization_g14.json')['config_sha256']
    return [r['run_id'] for r in rows if {r['train_split'], *r['eval_splits']} & RESTRICTED and approved.get(r['run_id']) != config_sha(r)]


def plan_file(arg):
    """A formal plan path, checked before the file is opened: records/formal_plan_<k>.json of this project only."""
    p = (ROOT / arg).resolve()
    if p.parent != ROOT / 'records' or not re.fullmatch(r'formal_plan_\d+\.json', p.name):
        raise SystemExit(f'{arg}: a plan is read only from records/formal_plan_<k>.json')
    return p


def plan_rows(plan, config_dir):
    """The rows of a formal plan, checked: regenerated from the plan's groups (formal_list), equal to the plan's run-id list, and each
    equal to its config file in config_dir. Any missing, extra-in-plan or changed row stops with its name."""
    rows = formal_list(plan['groups'])
    if [r['run_id'] for r in rows] != plan['run_ids']:
        raise SystemExit('plan run ids differ from the rows its groups generate')
    bad = [r['run_id'] for r in rows if not (config_dir / f'{r["run_id"]}.json').exists() or read_json(config_dir / f'{r["run_id"]}.json') != r]
    if bad:
        raise SystemExit(f'configs missing or different from the plan: {bad}')
    return rows


def authorize():
    """python g14_spec.py authorize records/formal_plan_<k>.json <user's words>: bind the user's approval to the full config of every
    row of that formal plan (checked by plan_rows against configs/formal)."""
    import time
    words = ' '.join(sys.argv[3:]); f = ROOT / 'records/authorization_g14.json'; a = read_json(f)
    rows = plan_rows(read_json(plan_file(sys.argv[2])), ROOT / 'configs/formal')
    for r in rows:
        check_run_id(r['run_id'])
        if r['run_id'] in a['config_sha256'] or (ROOT / 'results' / r['run_id']).exists():
            raise SystemExit(f'{r["run_id"]}: already approved or already has a result')
    shas = {r['run_id']: config_sha(r) for r in rows}
    a['approvals'].append(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), user_words=words, scope=f'{sys.argv[2]}: {len(rows)} formal rows', config_sha256=shas))
    a['config_sha256'].update(shas); a['run_ids'] += list(shas); dump(f, a)
    print('approved', len(shas), 'formal rows of', sys.argv[2])


if __name__ == '__main__':
    {'select-rows': select_rows, 'choose': choose, 'extend': extend, 'formal-rows': formal_rows, 'authorize': authorize}[sys.argv[1]]()
