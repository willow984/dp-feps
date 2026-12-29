"""Phase 23 fixed protocol (stdlib only).

Part L — vocabulary learning-rate sensitivity (no selection; every run is reported):
  A  SST-2 / RoBERTa-large  H64 at fixed V0, Vlow, Vlow2 (core C3, rates decay with the schedule) + frozen F (core C3)
  B  MNLI  / RoBERTa-large  H64 at fixed V0, Vlow, Vlow2 (core C1, C=10)                       + frozen F (core C1)
Part D — direction control extended to PubMed (same rules as phase-22 unit E):
  C  PubMed / RoBERTa-large  R32 (random, one public basis per run seed), W32 (top singular vectors of E0); S2 search
  D  PubMed / BERT-base      R32, W32; S2 search
Controls reused from phase 22 (same code, same day): H64 at the public selection and concurrent H32 for A/B;
concurrent H32 for C/D.
"""
import math

PHASE = 23
SHAPES = {'F': (0, 0), 'H32': (8, 4), 'H64': (16, 4), 'R32': (8, 4), 'W32': (8, 4)}
PUBLIC_SEED = 13
FORMAL_SEEDS = (13, 42, 2026, 7, 1234)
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
    'A': dict(task='SST2', model_name='roberta-large', short='SST2_RL', core_candidate='C3', core_factor=None,
              locked_geometry='data/geometry/SST2/roberta-large', H32_scale=.002012077161891786,
              new_geometry='data/geometry_phase22/SST2/roberta-large', core_coordinates=618585,
              scale_receipt='records/scale_phase22_A.json'),
    'B': dict(task='MNLI', model_name='roberta-large', short='MNLI_RL', core_candidate='C1', core_factor=.5,
              locked_geometry='data/geometry/MNLI/roberta-large', H32_scale=.022589000285915217,
              new_geometry='data/geometry_phase22/MNLI/roberta-large', core_coordinates=618585,
              scale_receipt='records/scale_phase22_B.json'),
    'C': dict(task='PM', model_name='roberta-large', short='PM_RL', core_candidate='C2', core_factor=.25,
              locked_geometry='data/geometry/roberta-large', H32_scale=.014947770659489795,
              new_geometry='data/geometry_phase23/PM/roberta-large', core_coordinates=618585,
              scale_receipt='records/scale_phase23_C.json'),
    'D': dict(task='PM', model_name='bert-base-uncased', short='PM_BB', core_candidate='C1', core_factor=.5,
              locked_geometry=None, H32_scale=.010448280316629529, H32_geometry='data/geometry_phase21/bert-base-uncased',
              new_geometry='data/geometry_phase23/PM/bert-base-uncased', core_coordinates=244794,
              scale_receipt='records/scale_phase23_D.json'),
}
# Fixed groups: declared candidates, no selection (part L).
FIXED = {('B', 'H64'): ('V0', 'Vlow', 'Vlow2'), ('A', 'H64'): ('V0', 'Vlow', 'Vlow2'),
         ('B', 'F'): ('none',), ('A', 'F'): ('none',)}
SEARCHED = [('C', 'R32'), ('C', 'W32'), ('D', 'R32'), ('D', 'W32')]
GROUP_ORDER = [('B', 'H64'), ('A', 'H64'), ('B', 'F'), ('A', 'F')] + SEARCHED
TAIL_BASE = .00158113883
S2_FACTORS = {'V0': .5, 'V1': 1., 'V2': 2., 'V3': 4., 'Vlow': .25, 'Vhigh': 8., 'Vlow2': .125}
S2_CANDIDATES = ('V0', 'V1', 'V2', 'V3')
TABLE = ('V0', 'V1', 'V2', 'V3', 'Vlow', 'Vhigh', 'Vlow2', 'none')
EXTENSION = {'V0': 'Vlow', 'V3': 'Vhigh'}
RULE = 'final_public_select_loss_ascending_unrounded_then_accuracy_descending_then_table_order'
C3_SCHEDULE = dict(candidate='C3', horizon=1000, denominator=999, kind='linear_no_warmup', multiplier=1.0, final_multiplier=0.1)


def groups():
    return list(GROUP_ORDER)


def searched_groups():
    return list(SEARCHED)


def tail_lr(candidate):
    return (4 * TAIL_BASE * S2_FACTORS[candidate]) * .25


def core_lr(unit):
    cell = CELLS[unit]
    return .002 if cell['core_candidate'] == 'C3' else .002 * cell['core_factor']


def run_id(unit, method, stage, candidate, seed):
    return f"P23_{CELLS[unit]['short']}_{method}_{stage}_{candidate}_R{seed}"


def fixed_lock(unit, method, candidate):
    return f'records/fixed_phase23_{unit}_{method}_{candidate}.json'


def geometry_files(unit, method, seed):
    cell = CELLS[unit]
    if method in ('F', 'H32'):
        if cell['locked_geometry']:
            return cell['locked_geometry'], 'public_left_q8.pt', 'public_right_r4.pt'
        return cell['H32_geometry'], 'public_left_q16.pt', 'public_right_r8.pt'
    if method == 'R32':
        return cell['new_geometry'], f'random_left_q8_s{seed}.pt', f'random_right_r4_s{seed}.pt'
    if method == 'W32':
        return cell['new_geometry'], 'weight_svd_left_q8.pt', 'weight_svd_right_r4.pt'
    return cell['new_geometry'], 'public_left_q16.pt', 'public_right_r8.pt'


def make_job(unit, method, stage, candidate, seed, *, scale):
    cell = CELLS[unit]; task = TASKS[cell['task']]
    if method not in SHAPES or stage not in ('public', 'formal') or candidate not in TABLE:
        raise ValueError('Undeclared cell')
    if (method == 'F') != (candidate == 'none'):
        raise ValueError('F has no vocabulary rate')
    if seed not in ((PUBLIC_SEED,) if stage == 'public' else FORMAL_SEEDS):
        raise ValueError('Undeclared repeat')
    k, r = SHAPES[method]
    gdir, qf, rf = geometry_files(unit, method, seed)
    fixed = (unit, method) in FIXED
    if method == 'F':
        lock = None
    elif fixed:
        lock = fixed_lock(unit, method, candidate)
    else:
        lock = f'records/selection_phase23_{unit}_{method}.json'
    row = dict(phase=PHASE, run_id=run_id(unit, method, stage, candidate, seed), unit=unit, task=cell['task'],
               model_name=cell['model_name'], method=method, k=k, r=r, stage=stage, candidate=candidate,
               core_candidate=cell['core_candidate'], seed=seed, steps=task['steps'], N=task['N'], q=task['q'],
               divisor=task['divisor'], C=task['C'], delta=1e-5, sigma=task['sigma'], epsilon_upper=task['epsilon_upper'],
               accounting_receipt_path=task['accounting'], learning_rate=core_lr(unit),
               tail_learning_rate=None if method == 'F' else tail_lr(candidate),
               schedule=dict(C3_SCHEDULE) if cell['core_candidate'] == 'C3' else None,
               tail_scale=None if method == 'F' else float(scale), geometry_dir=gdir, q_file=qf, r_file=rf,
               direction={'R32': 'random_orthonormal', 'W32': 'weight_svd_E0', 'F': None}.get(method, 'public_gradient'),
               train_split='public_train' if stage == 'public' else 'private_train',
               evaluation_split='public_select' if stage == 'public' else 'confirmation',
               evaluation_size=task['public_select_size'] if stage == 'public' else task['confirmation_size'],
               auxiliary_split=task['auxiliary'] if stage == 'formal' else None,
               selection_ref=None if stage == 'public' else lock, from_original_pretrained=True)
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
    return (GROUP_ORDER.index((row['unit'], row['method'])), 0 if row['stage'] == 'public' else 1,
            TABLE.index(row['candidate']), FORMAL_SEEDS.index(row['seed']) if row['stage'] == 'formal' else 0)
