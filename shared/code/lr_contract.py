"""Prespecified LR diagnostic contract. No private selection or adjustable horizon."""
import math

VERSION = 'lr_diagnostic_20261003_v1'
METHODS = ('H32', 'DP_SGD', 'DP_ADAM', 'DP_GRAPE')
CANDIDATES = ('C0', 'C1', 'C2', 'C3')
BASE_RATES = dict(H32=.002, DP_SGD=.01, DP_ADAM=.0001, DP_GRAPE=.0003)
SIGMA = 5.692702765576543
EPSILON_UPPER = 2.989971441128281
TAIL_LR = .00632455532
TAIL_SCALE = .020838808176941562
STEPS = 256
RULE = ['step256_all_document_mean_loss_ascending_unrounded',
        'step256_all_token_accuracy_descending_unrounded', 'candidate_C0_C1_C2_C3']


def learning_rate(row, step):
    horizon = row.get('steps', STEPS)
    if horizon not in (256, 1000) or isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= horizon:
        raise ValueError('LR clock must be a logical update in the declared horizon')
    candidate = row['candidate']
    if row['schedule'] != schedule(candidate, horizon):
        raise ValueError('Undeclared learning-rate schedule')
    multiplier = {'C0': 1., 'C1': .5, 'C2': .25}.get(candidate)
    if candidate == 'C3':
        multiplier = .1 if step == horizon else 1. - .9*(step-1)/(horizon-1)
    if multiplier is None:
        raise ValueError('Unknown candidate')
    value = float(row['learning_rate'])*multiplier
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Invalid learning rate')
    return value


def schedule(candidate, horizon=256):
    if candidate not in CANDIDATES or horizon not in (256, 1000):
        raise ValueError('Unknown candidate')
    return dict(candidate=candidate, horizon=horizon, denominator=horizon-1,
                kind='linear_no_warmup' if candidate == 'C3' else 'constant',
                multiplier={'C0': 1., 'C1': .5, 'C2': .25, 'C3': 1.}[candidate],
                final_multiplier=.1 if candidate == 'C3' else {'C0':1.,'C1':.5,'C2':.25}[candidate])


def make_job(method, candidate, seed, stage):
    if method not in METHODS or candidate not in CANDIDATES or stage not in ('public', 'formal'):
        raise ValueError('Undeclared experiment cell')
    if seed not in ((13,) if stage == 'public' else (13, 42, 2026)):
        raise ValueError('Undeclared repeat')
    return dict(version=VERSION, run_id=f'LR_{stage}_{method}_{candidate}_E3_R{seed}_T256',
                stage=stage, method=method, candidate=candidate, seed=seed, steps=256,
                epsilon_target=3, epsilon_upper=EPSILON_UPPER, sigma=SIGMA,
                learning_rate=BASE_RATES[method], schedule=schedule(candidate),
                tail_learning_rate=TAIL_LR if method == 'H32' else None, tail_scale=TAIL_SCALE,
                train_split='public_train' if stage=='public' else 'private_train',
                evaluation_split='public_select' if stage=='public' else 'old_dev',
                confirmation_splits=[] if stage=='public' else ['confirmation_10'])


def public_plan():
    return dict(version=VERSION, public=[make_job(m,c,13,'public') for c in CANDIDATES for m in METHODS],
                formal_template=dict(methods=list(METHODS), seeds=[13,42,2026], steps=256,
                                     selected_candidate_only=True), selection_rule=RULE)


def formal_plan(winners, selection_hash):
    if set(winners) != set(METHODS) or any(c not in CANDIDATES for c in winners.values()):
        raise ValueError('Four locked winners are required')
    rows=[]
    for seed in (13,42,2026):
        for method in METHODS:
            row=make_job(method,winners[method],seed,'formal')
            row['selection_lock_sha256']=selection_hash
            rows.append(row)
    return dict(version=VERSION, selection_lock_sha256=selection_hash, formal=rows)


def validate_plan(plan, stage='public', selection=None, selection_hash=None):
    expected = public_plan() if stage=='public' else formal_plan(selection['winners'],selection_hash)
    if plan != expected:
        raise RuntimeError('Job matrix, data route, LR or mechanism differs from fixed protocol')
    return dict(public_runs=16, formal_runs=12, total_runs=28, public_updates=4096,
                formal_updates=3072, total_updates=7168, endpoint_evaluations=12)


def choose(results):
    if len(results)!=16 or {(r['method'],r['candidate']) for r in results}!={(m,c) for m in METHODS for c in CANDIDATES}:
        raise RuntimeError('All 16 complete public candidates are required')
    for row in results:
        if row['steps']!=256 or row['status']!='complete' or not all(math.isfinite(row[k]) for k in ('loss','accuracy')):
            raise RuntimeError('Incomplete or nonfinite candidate; entire method group needs explicit repair')
    return {m:min((r for r in results if r['method']==m),
                  key=lambda r:(r['loss'],-r['accuracy'],CANDIDATES.index(r['candidate'])))['candidate'] for m in METHODS}


def stage_splits(stage, smoke=False):
    if stage not in ('public','formal') or (smoke and stage!='public'):
        raise ValueError('Smoke is public only; explicit public/formal stage required')
    return ('public_train','public_select') if stage=='public' else ('private_train','old_dev')
