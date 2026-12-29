"""Phase 19 fixed protocol (stdlib only): vocabulary coefficient size k x r.

F     frozen vocabulary                    (rank-1 core + biases)
H32   Q V x 8,  R h x 4, A 8 x 4            (historical locked geometry)
H64   Q V x 16, R h x 4, A 16 x 4           (new public geometry, nested)
H128  Q V x 16, R h x 8, A 16 x 8           (new public geometry, nested)
"""
import math

PHASE = 19
METHODS = ('F', 'H32', 'H64', 'H128')
SHAPES = {'H32': (8, 4), 'H64': (16, 4), 'H128': (16, 8)}
PUBLIC_SEED = 13
FORMAL_SEEDS = (13, 42, 2026, 7, 1234)
UNITS = ('A', 'B', 'C')
UNIT_PRIORITY = {'C': 0, 'B': 1, 'A': 2}
METHOD_PRIORITY = {'H128': 0, 'H64': 1, 'H32': 2, 'F': 3}

TASKS = {
    'PM': dict(N=1024, q=.25, divisor=256, C=.5, steps=256, sigma=5.692702765576543,
               epsilon_upper=2.989971441128281, public_select_size=256, confirmation_size=1024,
               accounting='records/source_accounting_PM.json', auxiliary=None),
    'SST2': dict(N=1024, q=1/16, divisor=64, C=.5, steps=1000, sigma=3.080323512232441,
                 epsilon_upper=2.766660472433619, public_select_size=256, confirmation_size=872,
                 accounting='records/source_accounting_SST2.json', auxiliary=None),
    'MNLI': dict(N=1536, q=1/24, divisor=64, C=10., steps=1000, sigma=2.7898571652093764,
                 epsilon_upper=1.981085005061166, public_select_size=384, confirmation_size=1500,
                 accounting='records/source_accounting_MNLI.json', auxiliary='confirmation_mismatched'),
}
CELLS = {
    'A': dict(task='PM', short='PM_RB', core_candidate='C2', core_factor=.25,
              locked_geometry='data/geometry/roberta-base', H32_scale=.020838516634648047,
              Q8='5a58bddca3eb0aab77f7f2781f69e0a29f5d1c22d070a096af9e36730a6bc8e5',
              R4='b41fb7a02676ac731de56d1364dd387bb4924083987b22134adc826af125001a',
              reuse=dict(F='P17_PM_RB_F_formal_none_R{seed}', H32='P17_PM_RB_S_formal_{cand}_R{seed}',
                         H32_public='P17_PM_RB_S_public_{cand}_R13', H32_lock='selection_phase17_B_S.json')),
    'B': dict(task='SST2', short='SST2_RB', core_candidate='C2', core_factor=.25,
              locked_geometry='data/geometry/SST2/roberta-base', H32_scale=.001952023912005509,
              Q8='a1f3b2c3bcb0721099a12cfaf66615b36d2c9048c394ebc509a9dc181cd6091f',
              R4='13983f1ac1e235f01c18a0aedcf7e279747e5366c134765fda8626301850205a',
              reuse=dict(F='P17_SST2_RB_F_formal_none_R{seed}', H32='P17_SST2_RB_S_formal_{cand}_R{seed}',
                         H32_public='P17_SST2_RB_S_public_{cand}_R13', H32_lock='selection_phase17_A_S.json')),
    'C': dict(task='MNLI', short='MNLI_RB', core_candidate='C1', core_factor=.5,
              locked_geometry='data/geometry/MNLI/roberta-base', H32_scale=.03276162340898085,
              Q8='1a23ff99937d280cd70062e6d21addeccde01401926b43c181789373aced0470',
              R4='37b0ffdcca1f091f04f4d1b313cb70e4b5e8409ef6761e21a3df28784e13885f', reuse=None),
}
P17_ROOT = '/home/ly/projects/DP-GRAPE/dpgrape_multimodel_phase17_vocab_split_4090_20261025'
NEW_GEOMETRY = 'data/geometry_phase19/{task}'
TAIL_BASE = .00158113883
S2_FACTORS = {'V0': .5, 'V1': 1., 'V2': 2., 'V3': 4., 'Vlow': .25, 'Vhigh': 8.}
S2_CANDIDATES = ('V0', 'V1', 'V2', 'V3')
TABLE = S2_CANDIDATES + ('Vlow', 'Vhigh')
EXTENSION = {'V0': 'Vlow', 'V3': 'Vhigh'}
RULE = 'final_public_select_loss_ascending_unrounded_then_accuracy_descending_then_table_order'
CORE_COORDINATES = 264537


def tail_coordinates(method):
    return 0 if method == 'F' else math.prod(SHAPES[method])


def core_lr(unit):
    return .002 * CELLS[unit]['core_factor']  # same arithmetic as lr_contract (0.002*multiplier)


def tail_lr(candidate):
    # Effective rate; equals the legacy 0.00632455532*multiplier for V1 (C2) and V2 (C1).
    return (4 * TAIL_BASE * S2_FACTORS[candidate]) * .25


def new_groups(unit):
    """Groups trained in phase 19 (the others are reused from phase 17)."""
    return ('H64', 'H128') if CELLS[unit]['reuse'] else ('F', 'H32', 'H64', 'H128')


def searched(unit):
    return tuple(m for m in new_groups(unit) if m != 'F')


def run_id(unit, method, stage, candidate, seed):
    return f"P19_{CELLS[unit]['short']}_{method}_{stage}_{candidate}_R{seed}"


def make_job(unit, method, stage, candidate, seed, *, scale=None):
    cell = CELLS[unit]; task = TASKS[cell['task']]
    if method not in METHODS or stage not in ('public', 'formal'):
        raise ValueError('Undeclared cell')
    if method == 'F' and (stage != 'formal' or candidate != 'none'):
        raise ValueError('F has no vocabulary search')
    if method != 'F' and candidate not in S2_FACTORS:
        raise ValueError('Undeclared vocabulary candidate')
    if seed not in ((PUBLIC_SEED,) if stage == 'public' else FORMAL_SEEDS):
        raise ValueError('Undeclared repeat')
    k, r = SHAPES.get(method, (0, 0))
    geometry = cell['locked_geometry'] if method in ('F', 'H32') else NEW_GEOMETRY.format(task=cell['task'])
    row = dict(phase=PHASE, run_id=run_id(unit, method, stage, candidate, seed), unit=unit, task=cell['task'],
               model_name='roberta-base', method=method, k=k, r=r, stage=stage, candidate=candidate,
               core_candidate=cell['core_candidate'], seed=seed, steps=task['steps'], N=task['N'], q=task['q'],
               divisor=task['divisor'], C=task['C'], delta=1e-5, sigma=task['sigma'],
               epsilon_upper=task['epsilon_upper'], accounting_receipt_path=task['accounting'],
               learning_rate=core_lr(unit), tail_learning_rate=None if method == 'F' else tail_lr(candidate),
               tail_scale=None if method == 'F' else float(scale), geometry_dir=geometry,
               q_file='public_left_q8.pt' if method in ('F', 'H32') else 'public_left_q16.pt',
               r_file='public_right_r4.pt' if method in ('F', 'H32') else 'public_right_r8.pt',
               train_split='public_train' if stage == 'public' else 'private_train',
               evaluation_split='public_select' if stage == 'public' else 'confirmation',
               evaluation_size=task['public_select_size'] if stage == 'public' else task['confirmation_size'],
               auxiliary_split=task['auxiliary'] if stage == 'formal' else None,
               selection_ref=None if (method == 'F' or stage == 'public') else f'records/selection_phase19_{unit}_{method}.json',
               from_original_pretrained=True)
    if method != 'F' and not (math.isfinite(row['tail_scale']) and row['tail_scale'] > 0):
        raise ValueError('Positive public scale required')
    return row


def choose(rows):
    if not rows or len({r['candidate'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate candidates')
    for r in rows:
        if not math.isfinite(r['loss']) or not 0 <= r['accuracy'] <= 1:
            raise ValueError('Invalid public endpoint')
    return min(rows, key=lambda r: (r['loss'], -r['accuracy'], TABLE.index(r['candidate'])))['candidate']


def priority(row):
    return (0 if row['stage'] == 'public' else 1, UNIT_PRIORITY[row['unit']], METHOD_PRIORITY[row['method']],
            TABLE.index(row['candidate']) if row['candidate'] in TABLE else 0, row['seed'])
