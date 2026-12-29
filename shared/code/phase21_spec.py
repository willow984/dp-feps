"""Phase 21 fixed protocol (stdlib only): H64 on PubMed / RoBERTa-large and PubMed / BERT-base-uncased.

Historical F / Ew / H32 (n=3) are NOT rerun (user decision 2026-10-28); only H64 is trained.
"""
import math

PHASE = 21
UNITS = ('A', 'B')
SHAPES = {'H32': (8, 4), 'H64': (16, 4)}
PUBLIC_SEED = 13
FORMAL_SEEDS = (13, 42, 2026, 7, 1234)
CONTEXT = dict(task='PM', N=1024, q=.25, divisor=256, C=.5, steps=256, sigma=5.692702765576543,
               epsilon_upper=2.989971441128281, accounting='records/source_accounting_PM.json',
               public_select_size=256, confirmation_size=1024)
CELLS = {
    'A': dict(model_name='roberta-large', short='PM_RL', core_candidate='C2', core_factor=.25,
              locked_geometry='data/geometry/roberta-large', H32_scale=.014947770659489795,
              Q8='ba95bc0bc1c62f5d2b788fa43488bfb11857166ee393b88e0cd7e6c60de17ba2',
              R4='a554b5873606ffd63dd0f4be05ff0824d77f833f21d281cec484635e1b897e81',
              core_coordinates=618585, historical=dict(F=70.849, Ew=70.727, H32=70.952)),
    'B': dict(model_name='bert-base-uncased', short='PM_BB', core_candidate='C1', core_factor=.5,
              locked_geometry=None, H32_scale=.010448280316629529, Q8=None, R4=None,
              core_coordinates=244794, historical=dict(F=58.792, Ew=58.763, H32=58.780)),
}
NEW_GEOMETRY = 'data/geometry_phase21/{model}'
TAIL_BASE = .00158113883
S2_FACTORS = {'V0': .5, 'V1': 1., 'V2': 2., 'V3': 4., 'Vlow': .25, 'Vhigh': 8.}
S2_CANDIDATES = ('V0', 'V1', 'V2', 'V3')
TABLE = S2_CANDIDATES + ('Vlow', 'Vhigh')
EXTENSION = {'V0': 'Vlow', 'V3': 'Vhigh'}
RULE = 'final_public_select_loss_ascending_unrounded_then_accuracy_descending_then_table_order'
SEARCHED = ('H64',)
UNIT_PRIORITY = {'A': 0, 'B': 1}   # RoBERTa-large first (longer jobs)


def core_lr(unit):
    return .002 * CELLS[unit]['core_factor']


def tail_lr(candidate):
    return (4 * TAIL_BASE * S2_FACTORS[candidate]) * .25


def run_id(unit, method, stage, candidate, seed):
    return f"P21_{CELLS[unit]['short']}_{method}_{stage}_{candidate}_R{seed}"


def make_job(unit, method, stage, candidate, seed, *, scale):
    if method not in ('F', 'H32', 'H64') or stage not in ('public', 'formal'):
        raise ValueError('Undeclared cell')
    cell = CELLS[unit]; c = CONTEXT
    k, r = SHAPES.get(method, (0, 0))
    geometry = NEW_GEOMETRY.format(model=cell['model_name'])
    return dict(phase=PHASE, run_id=run_id(unit, method, stage, candidate, seed), unit=unit, task='PM',
                model_name=cell['model_name'], method=method, k=k, r=r, stage=stage, candidate=candidate,
                core_candidate=cell['core_candidate'], seed=seed, steps=c['steps'], N=c['N'], q=c['q'],
                divisor=c['divisor'], C=c['C'], delta=1e-5, sigma=c['sigma'], epsilon_upper=c['epsilon_upper'],
                accounting_receipt_path=c['accounting'], learning_rate=core_lr(unit),
                tail_learning_rate=None if method == 'F' else tail_lr(candidate),
                tail_scale=None if method == 'F' else float(scale), geometry_dir=geometry,
                q_file='public_left_q16.pt', r_file='public_right_r8.pt',
                train_split='public_train' if stage == 'public' else 'private_train',
                evaluation_split='public_select' if stage == 'public' else 'confirmation',
                evaluation_size=c['public_select_size'] if stage == 'public' else c['confirmation_size'],
                auxiliary_split=None,
                selection_ref=None if stage == 'public' else f'records/selection_phase21_{unit}_{method}.json',
                from_original_pretrained=True)


def choose(rows):
    if not rows or len({r['candidate'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate candidates')
    for r in rows:
        if not math.isfinite(r['loss']) or not 0 <= r['accuracy'] <= 1:
            raise ValueError('Invalid public endpoint')
    return min(rows, key=lambda r: (r['loss'], -r['accuracy'], TABLE.index(r['candidate'])))['candidate']


def priority(row):
    return (0 if row['stage'] == 'public' else 1, UNIT_PRIORITY[row['unit']],
            TABLE.index(row['candidate']) if row['candidate'] in TABLE else 0, row['seed'])
