"""Phase 21 engine = phase19_engine.Engine with a model-dependent carrier (RoBERTa RankCarrier or BertRankCarrier).

Clipping/noise (phase-6 C-parameterised functions, identical to the phase-17/19 path at C=0.5) and the carrier
Adam are reused unchanged.
"""
import torch
from settings import ROOT
from h32_reference import Adam
from phase19_engine import noise_scales, clipped_query
from phase21_models import carrier_class


class Engine:
    def __init__(self, net, row, loss_fn, *, expected_core):
        self.model, self.method, self.row = net, row['method'], row
        self.sigma, self.divisor, self.C = float(row['sigma']), int(row['divisor']), float(row['C'])
        self.arm = 'F' if self.method == 'F' else 'H32'
        self.core_noise, self.tail_noise = noise_scales(self.arm, self.sigma, self.C)
        cls = carrier_class(row['model_name'])
        self.carrier = cls(net, row['seed'], self.arm, k=row['k'] or 8, r=row['r'] or 4,
                           tail_scale=1. if self.arm == 'F' else float(row['tail_scale']),
                           geometry_dir=ROOT / row['geometry_dir'], q_file=row['q_file'], r_file=row['r_file'], loss_fn=loss_fn)
        self.optimizer = Adam(self.carrier, row['learning_rate'], row['tail_learning_rate'], divisor=self.divisor)
        self.mask = self.carrier.tail_mask; self.device = self.mask.device
        self.total_coordinates = int(self.mask.numel()); self.tail_size = int(self.mask.sum())
        self.core_coordinates = self.total_coordinates - self.tail_size
        self.parameter_coordinates = sum(p.numel() for p in self.carrier.active)
        expected_tail = 0 if self.method == 'F' else row['k'] * row['r']
        if (self.core_coordinates, self.tail_size) != (expected_core, expected_tail):
            raise RuntimeError(f'DP coordinate inventory {self.core_coordinates}+{self.tail_size}')
        if {id(p) for p in net.parameters() if p.requires_grad} != {id(p) for p in self.carrier.active}:
            raise RuntimeError('Active parameter inventory differs from carrier')
        self.sums, self.step_count = None, 0

    def manifest(self):
        return self.carrier.manifest()

    def record_query(self, record, dropout_seed):
        torch.manual_seed(int(dropout_seed))
        return clipped_query(self.carrier.raw_gradient(record), self.mask, self.arm, self.carrier.tail_scale, self.C)

    def begin_step(self):
        if self.sums is not None:
            raise RuntimeError('Uncommitted logical step')
        self.carrier.check_frozen()
        self.sums = torch.zeros(self.total_coordinates, device=self.device, dtype=torch.float64)

    def accumulate(self, record, dropout_seed):
        self.sums.add_(self.record_query(record, dropout_seed))

    @torch.no_grad()
    def finish_step(self, streams):
        if self.sums is None:
            raise RuntimeError('No logical step')
        self.carrier.check_frozen()
        for tail, std in [(False, self.core_noise), (True, self.tail_noise)]:
            if std is None:
                continue
            mask = self.mask if tail else ~self.mask
            noise = streams.noise((int(mask.sum()),), self.device, std, tail=tail)
            if noise.shape != self.sums[mask].shape:
                raise RuntimeError('Gaussian shape mismatch')
            self.sums[mask] += noise
            self.optimizer.update(self.sums, tail=tail, divisor=self.divisor)
        self.sums = None; self.step_count += 1; self.carrier.check_frozen()
        if self.optimizer.state[False]['count'] != self.step_count or \
                self.optimizer.state[True]['count'] != (0 if self.method == 'F' else self.step_count):
            raise RuntimeError('Optimizer clock differs')
        return dict(gaussian_events=1, core_noise_events=1, tail_noise_events=int(self.tail_noise is not None),
                    optimizer_step=self.step_count, divisor=self.divisor, noise_multiplier=self.sigma, clip_C=self.C,
                    noise_core=self.core_noise, noise_tail=self.tail_noise, learning_rate=self.optimizer.rates[False],
                    tail_learning_rate=self.optimizer.rates[True] if self.method != 'F' else None,
                    tail_coordinates=self.tail_size, protected_coordinates=self.total_coordinates)

    def check_frozen(self):
        self.carrier.check_frozen()

    def small_state(self):
        """Vocabulary coefficients and all bias vectors only (a few MB); core weights are not saved."""
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters()
                if p.requires_grad and (n.endswith('.bias') or n == 'tail_vocabulary_coordinates')}

    def trainable_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad}


def build(net, row, loss_fn):
    from phase21_spec import CELLS
    return Engine(net, row, loss_fn, expected_core=CELLS[row['unit']]['core_coordinates'])
