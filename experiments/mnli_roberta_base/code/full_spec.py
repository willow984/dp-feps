"""Full-data plugin comparison, task-aware (Claude 2026-11-17; adapted from Codex's SST-2 spec, original in backups/).
Per task: clip C, public H32 scale and geometry, the unit of phase16_spec.CELLS used for the coordinate inventory."""
import math

METHODS = ('G-Ew', 'G-H32', 'L-F', 'L-H32')
TASKS = {'SST2': dict(C=.5, scale=.001952023912005509, unit='A', geometry='data/geometry/SST2/roberta-base'),
         'MNLI': dict(C=10., scale=.03276162340898085, unit='C', geometry='data/geometry/MNLI/roberta-base')}
INVENTORY = {'G-Ew': (2928729, 38603520), 'G-H32': (2928729, 32), 'L-F': (294912, 0), 'L-H32': (294912, 32)}


def validate_engine(row):
    t = TASKS[row['task']]
    if row['method'] not in METHODS or row['model_name'] != 'roberta-base' or row['unit'] != t['unit'] or row['geometry_dir'] != t['geometry']:
        raise ValueError('Undeclared full-data plugin context')
    if not isinstance(row['divisor'], int) or not 0 < row['q'] <= 1 or abs(row['N'] * row['q'] - row['divisor']) > .5:
        raise ValueError('Fixed divisor must be the rounded expected Poisson batch')
    if row['C'] != t['C'] or row['sigma'] <= 0 or row['steps'] < 1 or row['schedule'] != 'constant':
        raise ValueError('Invalid clipping/noise/horizon/schedule')
    if not math.isfinite(row['learning_rate']) or row['learning_rate'] <= 0:
        raise ValueError('Invalid core learning rate')
    if row['method'].endswith('H32') and (row['tail_learning_rate'] <= 0 or row['tail_scale'] != t['scale']):
        raise ValueError('Invalid H32 learning rate or public scale')
