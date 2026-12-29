"""Phase 17: shared-vs-split H32 vocabulary coefficients (stdlib only).

F  frozen vocabulary            (rank-1 core + biases; historical F)
S  shared A for both ends       (historical H32 complete scheme)
D  separate A_in / A_out        (64 coefficients, one clipping group)
O  output end only (A_out)      (input end stays E0)
"""
import math

PHASE = 17
METHODS = ('F', 'S', 'D', 'O')
S2_METHODS = ('S', 'D', 'O')
PUBLIC_SEED = 13
FORMAL_SEEDS = (13, 42, 2026, 7, 1234)
UNITS = ('A', 'B')
UNIT_ORDER = {'A': 0, 'B': 1}
METHOD_ORDER = {'O': 0, 'D': 1, 'S': 2, 'F': 3}

TASKS = {
    'SST2': dict(N=1024, q=1/16, divisor=64, C=.5, steps=1000, sigma=3.080323512232441,
                 epsilon_upper=2.766660472433619, public_select_size=256, confirmation_size=872,
                 accounting='records/source_accounting_SST2.json'),
    'PM': dict(N=1024, q=.25, divisor=256, C=.5, steps=256, sigma=5.692702765576543,
               epsilon_upper=2.989971441128281, public_select_size=256, confirmation_size=1024,
               accounting='records/source_accounting_PM.json'),
}
CELLS = {
    'A': dict(task='SST2', model_name='roberta-base', short='SST2_RB',
              geometry_dir='data/geometry/SST2/roberta-base', S_scale=.001952023912005509,
              Q='a1f3b2c3bcb0721099a12cfaf66615b36d2c9048c394ebc509a9dc181cd6091f',
              R='13983f1ac1e235f01c18a0aedcf7e279747e5366c134765fda8626301850205a',
              historical='dpgrape_multimodel_phase3_4090_20261005_v2/results/formal/SST2_RB_{method}_formal_C2_R{seed}'),
    'B': dict(task='PM', model_name='roberta-base', short='PM_RB',
              geometry_dir='data/geometry/roberta-base', S_scale=.020838516634648047,
              Q='5a58bddca3eb0aab77f7f2781f69e0a29f5d1c22d070a096af9e36730a6bc8e5',
              R='b41fb7a02676ac731de56d1364dd387bb4924083987b22134adc826af125001a',
              historical='dpgrape_multimodel_phase3_4090_20261005_v2/results/formal/PM_RB_{method}_formal_C2_R{seed}'),
}

# Historical H32 core: centre 0.002, candidate C2 (x1/4, constant). Computed
# exactly as the legacy lr_contract does (0.002*0.25), not as a new literal.
CORE_LR = .002 * .25
# Effective (already scheduled) vocabulary learning rates. Historical H32 ran at
# 0.00632455532*0.25 = V1. Same absolute grid as phases 15/16.
TAIL_BASE = .00158113883
S2_FACTORS = {'V0': .5, 'V1': 1., 'V2': 2., 'V3': 4., 'Vlow': .25, 'Vhigh': 8.}
S2_CANDIDATES = ('V0', 'V1', 'V2', 'V3')
EXTENSION = {'V0': 'Vlow', 'V3': 'Vhigh'}
ORDER = ('Vlow', 'V0', 'V1', 'V2', 'V3', 'Vhigh')
CORE_COORDINATES = 264537
TAIL_COORDINATES = {'F': 0, 'S': 32, 'D': 64, 'O': 32}
RULE = 'final_public_select_loss_ascending_unrounded_then_accuracy_descending_then_table_order'


def tail_lr(candidate):
    # 4*base*factor/4 keeps the legacy exact path for V1 (see test_phase17).
    return (4 * TAIL_BASE * S2_FACTORS[candidate]) * .25


def run_id(unit, method, stage, candidate, seed):
    return f"P17_{CELLS[unit]['short']}_{method}_{stage}_{candidate}_R{seed}"


def make_job(unit, method, stage, candidate, seed, *, scale=None, selection_ref=None):
    if unit not in CELLS or method not in METHODS or stage not in ('public', 'formal'):
        raise ValueError('Undeclared cell')
    if method == 'F' and (stage != 'formal' or candidate != 'none'):
        raise ValueError('F has no vocabulary search')
    if method != 'F' and candidate not in S2_FACTORS:
        raise ValueError('Undeclared vocabulary candidate')
    if seed not in ((PUBLIC_SEED,) if stage == 'public' else FORMAL_SEEDS):
        raise ValueError('Undeclared repeat')
    cell = CELLS[unit]; task = TASKS[cell['task']]
    row = dict(phase=PHASE, run_id=run_id(unit, method, stage, candidate, seed), unit=unit,
               task=cell['task'], model_name=cell['model_name'], method=method, stage=stage,
               candidate=candidate, core_candidate='C2', seed=seed, steps=task['steps'], N=task['N'],
               q=task['q'], divisor=task['divisor'], C=task['C'], delta=1e-5, sigma=task['sigma'],
               epsilon_upper=task['epsilon_upper'], accounting_receipt_path=task['accounting'],
               learning_rate=CORE_LR, tail_learning_rate=None if method == 'F' else tail_lr(candidate),
               tail_scale=None if method == 'F' else float(scale), geometry_dir=cell['geometry_dir'],
               train_split='public_train' if stage == 'public' else 'private_train',
               evaluation_split='public_select' if stage == 'public' else 'confirmation',
               evaluation_size=task['public_select_size'] if stage == 'public' else task['confirmation_size'],
               selection_ref=selection_ref, from_original_pretrained=True)
    if method != 'F' and not (math.isfinite(row['tail_scale']) and row['tail_scale'] > 0):
        raise ValueError('Positive public scale required')
    return row


def choose(rows):
    """rows: list of dict(candidate, loss, accuracy) from final public endpoints."""
    if not rows or len({r['candidate'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate candidates')
    for r in rows:
        if not math.isfinite(r['loss']) or not 0 <= r['accuracy'] <= 1:
            raise ValueError('Invalid public endpoint')
    table = S2_CANDIDATES + ('Vlow', 'Vhigh')  # declared table order, as in phases 15/16
    return min(rows, key=lambda r: (r['loss'], -r['accuracy'], table.index(r['candidate'])))['candidate']


def priority(row):
    return (UNIT_ORDER[row['unit']], METHOD_ORDER[row['method']], 0 if row['stage'] == 'public' else 1,
            ORDER.index(row['candidate']) if row['candidate'] in ORDER else 0, row['seed'])
