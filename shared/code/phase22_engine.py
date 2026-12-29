"""Phase 22 engine = phase21_engine.Engine (RoBERTa RankCarrier / BertRankCarrier, phase-6 clipping and noise,
h32_reference Adam) plus the historical C3 schedule.

For rows with schedule C3 the per-step rates are set by the legacy apply_logical_rate (phase-6 long_engine, verbatim):
core = 0.002 * m(t), vocabulary = rate * m(t), m(t) = 1 - 0.9 (t-1)/(T-1), m(T) = 0.1, called at the start of every
logical step. Constant-schedule rows keep the constant effective rates (identical to phases 19/21).
"""
import phase21_engine
from phase19_engine import legacy6
from phase22_spec import CELLS


class Engine(phase21_engine.Engine):
    def __init__(self, net, row, loss_fn, *, expected_core):
        super().__init__(net, row, loss_fn, expected_core=expected_core)
        if row.get('schedule'):
            if row['schedule']['candidate'] != 'C3':
                raise ValueError('Only the C3 schedule is declared')
            self.lr_row = dict(learning_rate=row['learning_rate'], tail_learning_rate=row['tail_learning_rate'],
                               candidate='C3', schedule=row['schedule'], steps=row['steps'], scale_tail_learning_rate=True)

    def begin_step(self):
        if self.sums is not None:
            raise RuntimeError('Uncommitted logical step')
        if hasattr(self, 'lr_row'):
            legacy6.apply_logical_rate(self)
        super().begin_step()


def build(net, row, loss_fn):
    return Engine(net, row, loss_fn, expected_core=CELLS[row['unit']]['core_coordinates'])
