"""SST-2 full-data plugin comparison; fixed settings, no selection stage."""
import math

METHODS = ('G-Ew', 'G-H32', 'L-F', 'L-H32')
SEEDS = (13, 42, 2026, 7, 1234)
N, BATCH, STEPS = 64005, 1024, 188
Q, DELTA, SIGMA = BATCH / N, 1 / (2 * N), .8314595889193571
SCALE = .001952023912005509
INVENTORY = {'G-Ew': (2928729, 38603520), 'G-H32': (2928729, 32),
             'L-F': (294912, 0), 'L-H32': (294912, 32)}


def config(method, seed):
    return dict(run_id=f'SST2FULL_{method.replace("-", "_")}_eps3_R{seed}', method=method,
                seed=seed, unit='A', task='SST2', model_name='roberta-base',
                N=N, q=Q, divisor=BATCH, steps=STEPS, C=.5, sigma=SIGMA,
                delta=DELTA, epsilon_target=3., epsilon_upper=3.,
                learning_rate=.0003 if method.startswith('G-') else .001,
                tail_learning_rate=.0063 if method.endswith('H32') else None,
                tail_scale=SCALE, geometry_dir='data/geometry/SST2/roberta-base',
                schedule='constant', candidate='fixed', core_candidate='fixed', tail_candidate='fixed',
                from_original_pretrained=True, secure_randomness=True, no_model_checkpoint=True,
                train_split='private_full', evaluation_split='glue_dev', public_data_only=False,
                batch_token_budget=2600, batch_cap=32)


def validate_engine(row):
    if row['method'] not in METHODS or row['model_name'] != 'roberta-base' or row['task'] != 'SST2':
        raise ValueError('Undeclared full-data plugin context')
    if row['divisor'] <= 0 or not 0 < row['q'] <= 1 or row['N'] * row['q'] != row['divisor']:
        raise ValueError('Fixed divisor must equal expected Poisson batch')
    if row['C'] != .5 or row['sigma'] <= 0 or row['steps'] < 1 or row['schedule'] != 'constant':
        raise ValueError('Invalid clipping/noise/horizon/schedule')
    if not math.isfinite(row['learning_rate']) or row['learning_rate'] <= 0:
        raise ValueError('Invalid core learning rate')
    if row['method'].endswith('H32') and (row['tail_learning_rate'] <= 0 or row['tail_scale'] != SCALE):
        raise ValueError('Invalid H32 learning rate or public scale')


def validate_formal(row):
    expected = config(row['method'], row['seed'])
    if row != expected or row['seed'] not in SEEDS:
        raise ValueError('Formal configuration differs from the frozen matrix')

