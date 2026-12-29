"""Phase 18 fixed protocol (stdlib only): GPT-2-small, E2E and PubMed continuation."""
import math

PHASE = 18
UNITS = ('A', 'B')
CELLS = {'A': dict(task='E2E', short='E2E'), 'B': dict(task='PMC', short='PMC')}
METHODS = ('R1-F', 'R1-H32', 'L-F', 'L-H32', 'R1-Ew')   # R1-Ew: G12 2026-11-27
S1_METHODS = ('R1-F', 'L-F')
S2_METHODS = ('R1-H32', 'L-H32')
PARENT = {'R1-H32': 'R1-F', 'L-H32': 'L-F'}
PUBLIC_SEED = 13
FORMAL_SEEDS = (13, 42, 2026)
CONTEXT = dict(N=1024, q=.25, divisor=256, C=.5, steps=256, sigma=5.692702765576543,
               epsilon_upper=2.989971441128281, delta=1e-5, accounting='records/source_accounting_PM.json',
               public_select_size=256)
CONFIRMATION_SIZE = {'E2E': 4693, 'PMC': 1024}
CENTERS = {'R1': .002, 'L': .001}
S1_CANDIDATES = ('E0', 'C0', 'C1', 'C2', 'C3', 'E1')
S2_CANDIDATES = ('V0', 'V1', 'V2', 'V3')
S1_FACTORS = {'E0': 2., 'C0': 1., 'C1': .5, 'C2': .25, 'C3': 1., 'E1': .125, 'E2': 4., 'E3': .0625}
S2_FACTORS = {'V0': .5, 'V1': 1., 'V2': 2., 'V3': 4., 'Vlow': .25, 'Vhigh': 8., 'Vlow2': .125, 'Vlow3': .0625, 'Vlow4': .03125}   # Vlow2/3: G12; Vlow4: G12b
EW_RATES = {'W0': 1e-5, 'W1': 3e-5, 'W2': 1e-4, 'W3': 3e-4, 'Wm1': 3e-6, 'W4': 1e-3, 'Wm2': 1e-6}   # Wm2: G12c   # G12: embedding learning rates of the Ew arm; Wm1 / W4: G12b
TAIL_BASE = .00158113883
EXTENSION = {'S1': {'E0': 'E2', 'E1': 'E3'}, 'S2': {'V0': 'Vlow', 'V3': 'Vhigh'}}
TABLE = {'S1': S1_CANDIDATES + ('E2', 'E3'), 'S2': S2_CANDIDATES + ('Vlow', 'Vhigh')}
RULE = 'final_public_select_loss_ascending_unrounded_then_token_accuracy_descending_then_table_order'
METHOD_PRIORITY = {'R1-H32': 0, 'L-H32': 1, 'R1-F': 2, 'L-F': 3}


def family(method):
    return 'R1' if method.startswith('R1') else 'L'


def multiplier(candidate, step, horizon=256):
    if isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= horizon:
        raise ValueError('Logical step outside the horizon')
    return (.1 if step == horizon else 1. - .9 * (step - 1) / (horizon - 1)) if candidate == 'C3' else 1.


def core_rate(row, step):
    return CENTERS[family(row['method'])] * S1_FACTORS[row['core_candidate']] * multiplier(row['core_candidate'], step)


def tail_rate(row, step):
    if row['method'] == 'R1-Ew':
        return EW_RATES[row['tail_candidate']] * multiplier(row['core_candidate'], step)
    if row['method'] not in S2_METHODS:
        return None
    return TAIL_BASE * S2_FACTORS[row['tail_candidate']] * multiplier(row['core_candidate'], step)


def run_id(unit, method, stage, core, tail, seed):
    return f"P18_{CELLS[unit]['short']}_{method}_{stage}_{core}_{tail}_R{seed}"


def make_job(unit, method, stage, core, tail, seed):
    if unit not in CELLS or method not in METHODS or stage not in ('public', 'formal'):
        raise ValueError('Undeclared cell')
    if core not in S1_FACTORS or (method in S2_METHODS) != (tail in S2_FACTORS) or (method in S1_METHODS and tail != 'none'):
        raise ValueError('Undeclared candidate pair')
    if seed not in ((PUBLIC_SEED,) if stage == 'public' else FORMAL_SEEDS):
        raise ValueError('Undeclared repeat')
    task = CELLS[unit]['task']
    search = None if stage == 'formal' else ('S1' if method in S1_METHODS else 'S2')
    return dict(phase=PHASE, run_id=run_id(unit, method, stage, core, tail, seed), unit=unit, task=task,
                model_name='gpt2', method=method, stage=stage, search_stage=search, core_candidate=core,
                tail_candidate=tail, candidate=core if method in S1_METHODS else tail, seed=seed,
                steps=CONTEXT['steps'], N=CONTEXT['N'], q=CONTEXT['q'], divisor=CONTEXT['divisor'], C=CONTEXT['C'],
                delta=CONTEXT['delta'], sigma=CONTEXT['sigma'], epsilon_upper=CONTEXT['epsilon_upper'],
                accounting_receipt_path=CONTEXT['accounting'], geometry_dir=f'data/geometry/{task}',
                train_split='public_train' if stage == 'public' else 'private_train',
                evaluation_split='public_select' if stage == 'public' else 'confirmation',
                evaluation_size=CONTEXT['public_select_size'] if stage == 'public' else CONFIRMATION_SIZE[task],
                generate=stage == 'formal' and task == 'E2E', from_original_pretrained=True)


def choose(rows, search):
    if not rows or len({r['candidate'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate candidates')
    for r in rows:
        if not math.isfinite(r['loss']) or not 0 <= r['accuracy'] <= 1:
            raise ValueError('Invalid public endpoint')
    order = TABLE[search]
    return min(rows, key=lambda r: (r['loss'], -r['accuracy'], order.index(r['candidate'])))['candidate']


def priority(row):
    return (0 if row['stage'] == 'public' else 1, METHOD_PRIORITY[row['method']], row['unit'], row['seed'])
