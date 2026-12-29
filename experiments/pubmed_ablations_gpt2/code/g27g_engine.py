"""G27 GPT-2 extension (2026-12-18, Claude; notes/G27_消融补全_Figure5-6_Table3-4_20261218.md). Rank-1 core R1 (core C1) with a shared k x r
vocabulary tail E = E0 + Q A R^T, Q = first k columns of row['q_file'], R = first r columns of row['r_file'] (row['geometry_dir']).
Rows keep method 'R1-H32' (same core, rates, clipping, noise and optimizer as G12) and add k, r, q_file, r_file. With k = 8, r = 4 and the
G12 files this is exactly phase18_model.GPT2Carrier(arm='H32'); the copied code differs only in the tail shape and the file names."""
import math, types
import torch
from torch import nn

from settings import ROOT
import phase18_spec as S
import phase18_model as PM
import phase18_engine as PE
from projectors import TensorProductProjector
from shared_vocabulary import projected_embedding, projected_linear

S.S2_FACTORS.setdefault('Vlow5', .015625)   # G27: one more step below G12's Vlow4 (runtime only; phase18_spec.py unchanged)


def install_hk(net, geometry_dir, q_file, r_file, k, r):
    q = torch.load(geometry_dir / q_file, map_location='cpu', weights_only=True)[:, :k].contiguous()
    rr = torch.load(geometry_dir / r_file, map_location='cpu', weights_only=True)[:, :r].contiguous()
    projector = TensorProductProjector(q, rr)
    base = net.transformer.wte.weight
    net.register_buffer(PM.LEFT, projector.left_basis.detach().to(base).clone())
    net.register_buffer(PM.RIGHT, projector.right_basis.detach().to(base).clone())
    a = nn.Parameter(torch.zeros(k, r, device=base.device, dtype=base.dtype))
    net.register_parameter(PM.COORDINATES, a)
    base.requires_grad_(False)
    wte, head = net.transformer.wte, net.lm_head

    def embedding_forward(module, input_ids):
        return projected_embedding(input_ids, module.weight, getattr(net, PM.LEFT), getattr(net, PM.COORDINATES),
                                   getattr(net, PM.RIGHT), padding_idx=module.padding_idx)

    def head_forward(module, hidden):
        return projected_linear(hidden, module.weight, getattr(net, PM.LEFT), getattr(net, PM.COORDINATES),
                                getattr(net, PM.RIGHT), None)
    wte.forward = types.MethodType(embedding_forward, wte)
    head.forward = types.MethodType(head_forward, head)
    return a, projector


class HKCarrier(PM.GPT2Carrier):
    """phase18_model.GPT2Carrier.__init__ (arm 'H32') with a k x r tail."""
    def __init__(self, model, seed, *, k, r, q_file, r_file, tail_scale, geometry_dir, loss_fn):
        from dpgrape.rand_projector_dp import RandProjectorDP
        self.loss_fn, self.arm, self.tail_scale, self.dynamic_inventory = loss_fn, 'H32', float(tail_scale), True
        self.model = model; self.device = next(model.parameters()).device
        actual = dict(model.named_parameters())
        for p in actual.values():
            p.requires_grad_(False)
        self.blocks, self.projectors, self.projector_seeds, offset = [], {}, {}, 0
        rng = torch.Generator().manual_seed(10000 + int(seed))
        self.implicit_word_info = None
        for name, p in actual.items():
            if name == PM.WORD:
                a, projector = install_hk(model, geometry_dir, q_file, r_file, k, r)
                self.projectors[PM.WORD] = projector
                self.blocks.append(dict(name=PM.WORD, parameter=a, tail=True, start=offset, end=offset + k * r,
                                        projected=False, shape=(k, r), actual_parameter_name=PM.COORDINATES,
                                        projection_implemented_in_forward=True))
                offset += k * r
                self.implicit_word_info = dict(mode=f'implicit shared two-axis word parameterization (GPT-2), {k} x {r}')
                continue
            projected = name.endswith(PM.CORE_SUFFIXES)
            if not projected and not name.endswith('.bias'):
                continue
            p.requires_grad_(True)
            shape = (max(p.shape), 1) if projected else tuple(p.shape)
            size = math.prod(shape)
            self.blocks.append(dict(name=name, parameter=p, tail=False, start=offset, end=offset + size,
                                    projected=projected, shape=shape))
            offset += size
            if projected:
                obj = RandProjectorDP(rank=1, rand_type='gaussian', scale=1., proj_type='std', nested=True,
                                      max_rank=24, projection_scale_mode='fixed_reference', projection_reference_rank=16)
                obj.update_seed(generator=rng); obj.generate(p.shape, p.dtype, p.device)
                self.projectors[name], self.projector_seeds[name] = obj, int(obj.seed)
        self.tail_mask = torch.zeros(offset, dtype=torch.bool, device=self.device)
        for b in self.blocks:
            if b['tail']:
                self.tail_mask[b['start']:b['end']] = True
        self.active_blocks = [b for b in self.blocks if b['parameter'].requires_grad]
        self.active = [b['parameter'] for b in self.active_blocks]
        c = model.config; inner = c.n_inner or 4 * c.n_embd
        self.expected_core_coordinates = c.n_layer * (11 * c.n_embd + 3 * inner) + c.n_embd
        if int((~self.tail_mask).sum()) != self.expected_core_coordinates:
            raise RuntimeError('GPT-2 rank-1 core inventory differs')
        self.frozen_versions = {n: p._version for n, p in model.named_parameters() if not p.requires_grad}
        self.frozen_versions.update({n: b._version for n, b in model.named_buffers()})
        if len(self.active) != len(self.blocks) or len({id(p) for p in self.active}) != len(self.active):
            raise RuntimeError('Duplicate/frozen carrier parameter')


class HKEngine(PE.R1Engine):
    """phase18_engine.R1Engine.__init__ with HKCarrier; begin_step / accumulate / finish_step inherited unchanged."""
    def __init__(self, net, row, loss_fn):
        self.model, self.row, self.method = net, row, row['method']
        assert self.method == 'R1-H32'
        self.arm, self.rule = 'H32', 'H32'
        self.sigma, self.divisor = float(row['sigma']), int(row['divisor'])
        if self.sigma > 0:
            self.core_noise, self.tail_noise = PE.noise_scales(self.rule, self.sigma)
        elif self.sigma == 0 and row.get('nonprivate'):
            self.core_noise, self.tail_noise = 0., 0.
        else:
            raise ValueError('sigma = 0 only for declared non-private rows')
        self.carrier = HKCarrier(net, row['seed'], k=row['k'], r=row['r'], q_file=row['q_file'], r_file=row['r_file'],
                                 tail_scale=row['tail_scale'], geometry_dir=ROOT / row['geometry_dir'], loss_fn=loss_fn)
        self.optimizer = PE.Adam(self.carrier, S.core_rate(row, 1), S.tail_rate(row, 1), divisor=self.divisor)
        self.mask = self.carrier.tail_mask; self.device = self.mask.device
        self.total_coordinates = int(self.mask.numel()); self.tail_size = int(self.mask.sum())
        self.core_coordinates = self.total_coordinates - self.tail_size
        self.active = list(self.carrier.active); self.sums = None; self.step_count = 0


def build(net, row, loss_fn):
    if 'k' not in row:
        return PE.build(net, row, loss_fn)
    expected = PM.inventory(net)['R1_core'] + row['k'] * row['r']
    worker = HKEngine(net, row, loss_fn)
    if worker.total_coordinates != expected:
        raise RuntimeError(f"DP coordinate count {worker.total_coordinates} != {expected}")
    worker.parameter_coordinates = sum(p.numel() for p in worker.active)
    return worker
