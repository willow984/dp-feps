"""Phase 23 engine = phase22_engine.Engine (C3 schedule via the legacy apply_logical_rate; constant rows unchanged);
only the expected core inventory comes from phase23_spec."""
import phase22_engine
from phase23_spec import CELLS


def build(net, row, loss_fn):
    return phase22_engine.Engine(net, row, loss_fn, expected_core=CELLS[row['unit']]['core_coordinates'])
