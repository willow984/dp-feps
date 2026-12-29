"""Claude 2026-11-27: RoBERTa-large full SST-2, DP-Adam + H32 (copied from dpgrape_sst2_full_adam_plugins_20261116; model, geometry, scale, inventory and learning rates changed)."""
import math

METHODS = ('A-Ew', 'A-H32')
SEEDS = (13, 42, 2026, 7, 1234)
N, BATCH, STEPS = 64005, 1024, 188
Q, DELTA, SIGMA = BATCH / N, 1 / (2 * N), .8314595889193571
SCALE = .002012077161891786   # data/geometry/SST2/roberta-large/metadata.json tail_scales.H32
INVENTORY = {'A-Ew': (303940697, 51471360), 'A-H32': (303940697, 32)}


def grouped(method):
    return method == 'A-H32'


def config(method, seed, lr, tlr):
    return dict(run_id=f'LSST2_{method.replace("-", "_")}_eps3_lr{lr:g}_tlr{tlr:g}_R{seed}', method=method,
                seed=seed, unit='A', task='SST2', model_name='roberta-large',
                N=N, q=Q, divisor=BATCH, steps=STEPS, C=.5, sigma=SIGMA,
                delta=DELTA, epsilon_target=3., epsilon_upper=3.,
                learning_rate=lr,
                tail_learning_rate=tlr,
                tail_scale=SCALE, geometry_dir='data/geometry/SST2/roberta-large',
                schedule='constant', candidate='fixed', core_candidate='fixed', tail_candidate='fixed',
                from_original_pretrained=True, secure_randomness=True, no_model_checkpoint=True,
                train_split='private_full', evaluation_split='glue_dev', public_data_only=False,
                batch_token_budget=1024, batch_cap=2)   # 2026-11-27: 4 -> 2, microbatch 4 exceeds 24 GiB on large (fp64 clip copy of 4 x 3.0e8 coordinates)


def validate_engine(row):
    if row['method'] not in METHODS or row['model_name'] != 'roberta-large' or row['task'] != 'SST2':
        raise ValueError('Undeclared full-data plugin context')
    if row['divisor'] <= 0 or not 0 < row['q'] <= 1 or row['N'] * row['q'] != row['divisor']:
        raise ValueError('Fixed divisor must equal expected Poisson batch')
    if row['C'] != .5 or row['sigma'] <= 0 or row['steps'] < 1 or row['schedule'] != 'constant':
        raise ValueError('Invalid clipping/noise/horizon/schedule')
    if not math.isfinite(row['learning_rate']) or row['learning_rate'] <= 0:
        raise ValueError('Invalid core learning rate')
    if row['method'].endswith('H32') and (row['tail_learning_rate'] <= 0 or row['tail_scale'] != SCALE):
        raise ValueError('Invalid H32 learning rate or public scale')

