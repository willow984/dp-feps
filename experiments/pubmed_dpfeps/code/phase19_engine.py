"""Phase 19 engine: F / H32 / H64 / H128 on the audited H32 complete-scheme carrier.

Only the vocabulary block shape (k x r) and its public geometry change.
- Carrier: h32_reference.Carrier with the hard-coded (8,4) word block generalised to (k,r);
  core routing, rank-1 projectors, biases and the implicit two-route adapter are unchanged.
- Clipping and noise: noise_scales / clipped_query from the phase-6 long_engine (verbatim,
  C-parameterised; at C=0.5 it reduces exactly to the phase-17 functions).
- Optimizer: h32_reference.Adam, unchanged.
No legacy file is modified.
"""
import importlib.util
import math
from pathlib import Path

import torch

from settings import ROOT
from h32_reference import Carrier, Adam, OMITTED
from projectors import TensorProductProjector
from implicit_carrier_adapter import install_implicit_word_tail, WORD
from phase19_spec import CORE_COORDINATES, METHODS, tail_coordinates

_spec = importlib.util.spec_from_file_location('phase6_long_engine', Path(__file__).with_name('legacy') / 'phase6_long_engine.py')
legacy6 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(legacy6)
noise_scales = legacy6.noise_scales      # (method, sigma, clip)
clipped_query = legacy6.clipped_query    # (raw, mask, method, tail_scale, clip)


class RankCarrier(Carrier):
    """Same as h32_reference.Carrier(arm='H32'/'F', dynamic_inventory=True) but with a (k, r) word block."""

    def __init__(self, model, seed, arm, *, k, r, tail_scale, geometry_dir, q_file, r_file, loss_fn):
        self.loss_fn = loss_fn
        if arm not in ('F', 'H32'):
            raise ValueError(arm)
        self.dynamic_inventory = True
        self._initialize_roberta(model, seed)
        self.arm, self.tail_scale = arm, float(tail_scale)
        if arm != 'F' and (not math.isfinite(self.tail_scale) or self.tail_scale <= 0):
            raise ValueError('A fixed positive public tail scale is required')
        core_before = [(b['name'], b['shape'], b['projected']) for b in self.blocks if not b['tail']]
        self.removed_tail_blocks, retained = [], []
        for b in self.blocks:
            if b['name'] in OMITTED or (b['name'] == WORD and arm == 'F'):
                b['parameter'].requires_grad_(False)
                self.frozen_versions[b['name']] = b['parameter']._version
                self.removed_tail_blocks.append(b['name']); continue
            if b['name'] == WORD:
                q = torch.load(Path(geometry_dir) / q_file, map_location='cpu', weights_only=True)
                rr = torch.load(Path(geometry_dir) / r_file, map_location='cpu', weights_only=True)
                if q.shape[1] < k or rr.shape[1] < r:
                    raise ValueError('Geometry has fewer directions than requested')
                # Nested public geometry: the first k / r columns of the saved bases.
                q, rr = q[:, :k].contiguous(), rr[:, :r].contiguous()
                self.projectors[WORD] = TensorProductProjector(q, rr)
                b['shape'] = (k, r)
            retained.append(b)
        self.blocks = retained
        offset = 0
        for b in self.blocks:
            b['start'] = offset; offset += math.prod(b['shape']); b['end'] = offset
        self.tail_mask = torch.zeros(offset, dtype=torch.bool, device=self.device)
        for b in self.blocks:
            if b['tail']:
                self.tail_mask[b['start']:b['end']] = True
        self.active_blocks = [b for b in self.blocks if b['parameter'].requires_grad]
        self.active = [b['parameter'] for b in self.active_blocks]
        self.implicit_word_info = install_implicit_word_tail(self) if arm == 'H32' else None
        expected = 0 if arm == 'F' else k * r
        if (int(self.tail_mask.sum()), int((~self.tail_mask).sum())) != (expected, self.expected_core_coordinates):
            raise RuntimeError('Coordinate inventory changed')
        if core_before != [(b['name'], b['shape'], b['projected']) for b in self.blocks if not b['tail']]:
            raise RuntimeError('Core routing changed')
        if len(self.active) != len(self.blocks) or len({id(p) for p in self.active}) != len(self.active):
            raise RuntimeError('Duplicate or frozen optimizer parameter')
        self.check_frozen()


class Engine:
    def __init__(self, net, row, loss_fn):
        method = row['method']
        if method not in METHODS:
            raise ValueError(method)
        self.model, self.method, self.row = net, method, row
        self.sigma, self.divisor, self.C = float(row['sigma']), int(row['divisor']), float(row['C'])
        self.arm = 'F' if method == 'F' else 'H32'
        self.core_noise, self.tail_noise = noise_scales(self.arm, self.sigma, self.C)
        self.carrier = RankCarrier(net, row['seed'], self.arm, k=row['k'] or 8, r=row['r'] or 4,
                                   tail_scale=1. if self.arm == 'F' else float(row['tail_scale']),
                                   geometry_dir=ROOT / row['geometry_dir'], q_file=row['q_file'],
                                   r_file=row['r_file'], loss_fn=loss_fn)
        self.optimizer = Adam(self.carrier, row['learning_rate'], row['tail_learning_rate'], divisor=self.divisor)
        self.mask = self.carrier.tail_mask; self.device = self.mask.device
        self.total_coordinates = int(self.mask.numel()); self.tail_size = int(self.mask.sum())
        self.core_coordinates = self.total_coordinates - self.tail_size
        self.parameter_coordinates = sum(p.numel() for p in self.carrier.active)
        if (self.core_coordinates, self.tail_size) != (CORE_COORDINATES, tail_coordinates(method)):
            raise RuntimeError(f'DP coordinate inventory {self.core_coordinates}+{self.tail_size}')
        if {id(p) for p in net.parameters() if p.requires_grad} != {id(p) for p in self.carrier.active}:
            raise RuntimeError('Active parameter inventory differs from carrier')
        self.sums, self.step_count = None, 0

    def manifest(self):
        return self.carrier.manifest()

    def record_query(self, record, dropout_seed):
        torch.manual_seed(int(dropout_seed))
        raw = self.carrier.raw_gradient(record)
        return clipped_query(raw, self.mask, self.arm, self.carrier.tail_scale, self.C)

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
        if self.optimizer.state[False]['count'] != self.step_count:
            raise RuntimeError('Core optimizer clock differs')
        if self.optimizer.state[True]['count'] != (0 if self.method == 'F' else self.step_count):
            raise RuntimeError('Tail optimizer clock differs')
        return dict(gaussian_events=1, core_noise_events=1, tail_noise_events=int(self.tail_noise is not None),
                    optimizer_step=self.step_count, divisor=self.divisor, noise_multiplier=self.sigma, clip_C=self.C,
                    noise_core=self.core_noise, noise_tail=self.tail_noise, learning_rate=self.optimizer.rates[False],
                    tail_learning_rate=self.optimizer.rates[True] if self.method != 'F' else None,
                    tail_coordinates=self.tail_size, protected_coordinates=self.total_coordinates)

    def check_frozen(self):
        self.carrier.check_frozen()

    def trainable_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad}


def build(net, row, loss_fn):
    return Engine(net, row, loss_fn)
