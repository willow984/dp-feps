"""Phase 22 fixed protocol (stdlib only).

Units
  A  SST-2 / RoBERTa-large   H64, H128   core C3 (linear 1 -> 0.1, base 0.002; vocabulary rate scaled the same way)
  B  MNLI  / RoBERTa-large   H64, H128   core C1 (constant 0.001), C=10, mismatched auxiliary
  C  PubMed / RoBERTa-large  H128        core C2 (constant 0.0005)
  D  PubMed / BERT-base      H128        core C1 (constant 0.001)
  E  PubMed / RoBERTa-base   direction control at k x r = 8 x 4:
       R32  random orthonormal Q, R (one public seed per run), W32  top singular vectors of E0 (LoRA-XS style),
       H32  public-gradient directions (locked), rerun at the phase-17 public selection (V2), formal only.
Historical F / Ew / H32 rows of table 1 (n=3) are the controls of A-D and are not rerun.
"""
import math

PHASE = 22
SHAPES = {'H32': (8, 4), 'H64': (16, 4), 'H128': (16, 8), 'R32': (8, 4), 'W32': (8, 4)}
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
              locked_geometry='data/geometry/SST2/roberta-large', H32_scale=.002012077161891786, H32_candidate='V3',
              new_geometry='data/geometry_phase22/SST2/roberta-large', core_coordinates=618585,
              methods=('H64', 'H128'), historical=dict(F=92.317, Ew=91.934, H32=92.317)),
    'B': dict(task='MNLI', model_name='roberta-large', short='MNLI_RL', core_candidate='C1', core_factor=.5,
              locked_geometry='data/geometry/MNLI/roberta-large', H32_scale=.022589000285915217, H32_candidate='V2',
              new_geometry='data/geometry_phase22/MNLI/roberta-large', core_coordinates=618585,
              methods=('H64', 'H128'), historical=dict(F=68.067, Ew=68.356, H32=68.444)),
    'C': dict(task='PM', model_name='roberta-large', short='PM_RL', core_candidate='C2', core_factor=.25,
              locked_geometry='data/geometry/roberta-large', H32_scale=.014947770659489795, H32_candidate='V1',
              new_geometry='data/geometry_phase21/roberta-large', core_coordinates=618585,
              methods=('H128',), historical=dict(F=70.849, Ew=70.727, H32=70.952, H64=70.958)),
    'D': dict(task='PM', model_name='bert-base-uncased', short='PM_BB', core_candidate='C1', core_factor=.5,
              locked_geometry=None, H32_scale=.010448280316629529, H32_candidate='V2',
              new_geometry='data/geometry_phase21/bert-base-uncased', core_coordinates=244794,
              methods=('H128',), historical=dict(F=58.792, Ew=58.763, H32=58.780, H64=58.838)),
    'E': dict(task='PM', model_name='roberta-base', short='PM_RB', core_candidate='C2', core_factor=.25,
              locked_geometry='data/geometry/roberta-base', H32_scale=.020838516634648047, H32_candidate='V2',
              new_geometry='data/geometry_phase22/PM/roberta-base', core_coordinates=264537,
              methods=('R32', 'W32', 'H32'), historical=dict(F=65.373, H32=65.540)),   # phase-19 concurrent n=5
}
# Formal-only H32 groups (no new search): E reruns the phase-17 public selection; A-D rerun the historical table-1
# H32 configuration concurrently (n=5) as same-time controls for H64 / H128.
FIXED = {('E', 'H32'): dict(candidate='V2', lock='records/selection_phase17_B_S.json'),
         ('A', 'H32'): dict(candidate='V3', lock='records/selection_phase22_A_H32_historical.json'),
         ('B', 'H32'): dict(candidate='V2', lock='records/selection_phase22_B_H32_historical.json'),
         ('C', 'H32'): dict(candidate='V1', lock='records/selection_phase22_C_H32_historical.json'),
         ('D', 'H32'): dict(candidate='V2', lock='records/selection_phase22_D_H32_historical.json')}
TAIL_BASE = .00158113883
S2_FACTORS = {'V0': .5, 'V1': 1., 'V2': 2., 'V3': 4., 'Vlow': .25, 'Vhigh': 8.}
S2_CANDIDATES = ('V0', 'V1', 'V2', 'V3')
TABLE = S2_CANDIDATES + ('Vlow', 'Vhigh')
EXTENSION = {'V0': 'Vlow', 'V3': 'Vhigh'}
RULE = 'final_public_select_loss_ascending_unrounded_then_accuracy_descending_then_table_order'
# Dispatch order: requested H64 (+ their concurrent H32), direction control, PubMed H128 (+ H32), classification H128.
GROUP_ORDER = [('A', 'H64'), ('B', 'H64'), ('A', 'H32'), ('B', 'H32'), ('E', 'R32'), ('E', 'W32'), ('E', 'H32'),
               ('C', 'H128'), ('D', 'H128'), ('C', 'H32'), ('D', 'H32'), ('A', 'H128'), ('B', 'H128')]
C3_SCHEDULE = dict(candidate='C3', horizon=1000, denominator=999, kind='linear_no_warmup', multiplier=1.0, final_multiplier=0.1)


def groups():
    return list(GROUP_ORDER)


def searched_groups():
    return [g for g in GROUP_ORDER if g not in FIXED]


def tail_lr(candidate):
    """Effective (constant schedules) or initial (C3) vocabulary rate; same arithmetic as phase 19."""
    return (4 * TAIL_BASE * S2_FACTORS[candidate]) * .25


def core_lr(unit):
    cell = CELLS[unit]
    return .002 if cell['core_candidate'] == 'C3' else .002 * cell['core_factor']


def run_id(unit, method, stage, candidate, seed):
    return f"P22_{CELLS[unit]['short']}_{method}_{stage}_{candidate}_R{seed}"


def geometry_files(unit, method, seed):
    cell = CELLS[unit]
    if method == 'H32' and cell['locked_geometry']:
        return cell['locked_geometry'], 'public_left_q8.pt', 'public_right_r4.pt'
    # BERT has no locked H32 file: H32 = first 8 / 4 columns of the phase-21 public Q16 / R8 (as in phase 21).
    if method == 'R32':
        return cell['new_geometry'], f'random_left_q8_s{seed}.pt', f'random_right_r4_s{seed}.pt'
    if method == 'W32':
        return cell['new_geometry'], 'weight_svd_left_q8.pt', 'weight_svd_right_r4.pt'
    return cell['new_geometry'], 'public_left_q16.pt', 'public_right_r8.pt'


def make_job(unit, method, stage, candidate, seed, *, scale):
    cell = CELLS[unit]; task = TASKS[cell['task']]
    if method not in SHAPES or stage not in ('public', 'formal') or candidate not in S2_FACTORS:
        raise ValueError('Undeclared cell')
    if seed not in ((PUBLIC_SEED,) if stage == 'public' else FORMAL_SEEDS):
        raise ValueError('Undeclared repeat')
    k, r = SHAPES[method]
    gdir, qf, rf = geometry_files(unit, method, seed)
    fixed = FIXED.get((unit, method))
    lock = fixed['lock'] if fixed else f'records/selection_phase22_{unit}_{method}.json'
    row = dict(phase=PHASE, run_id=run_id(unit, method, stage, candidate, seed), unit=unit, task=cell['task'],
               model_name=cell['model_name'], method=method, k=k, r=r, stage=stage, candidate=candidate,
               core_candidate=cell['core_candidate'], seed=seed, steps=task['steps'], N=task['N'], q=task['q'],
               divisor=task['divisor'], C=task['C'], delta=1e-5, sigma=task['sigma'], epsilon_upper=task['epsilon_upper'],
               accounting_receipt_path=task['accounting'], learning_rate=core_lr(unit), tail_learning_rate=tail_lr(candidate),
               schedule=dict(C3_SCHEDULE) if cell['core_candidate'] == 'C3' else None,
               tail_scale=float(scale), geometry_dir=gdir, q_file=qf, r_file=rf,
               direction={'R32': 'random_orthonormal', 'W32': 'weight_svd_E0'}.get(method, 'public_gradient'),
               train_split='public_train' if stage == 'public' else 'private_train',
               evaluation_split='public_select' if stage == 'public' else 'confirmation',
               evaluation_size=task['public_select_size'] if stage == 'public' else task['confirmation_size'],
               auxiliary_split=task['auxiliary'] if stage == 'formal' else None,
               selection_ref=None if stage == 'public' else lock, from_original_pretrained=True)
    if not (math.isfinite(row['tail_scale']) and row['tail_scale'] > 0):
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
