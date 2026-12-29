"""Phase 18 engines on GPT-2-small. Privacy pieces are the audited ones, unchanged:

R1-F / R1-H32: GPT2Carrier + long_engine.clipped_query + noise_scales + h32_reference.Adam
               (identical to the RoBERTa H32 complete-scheme engine).
L-F:           dp_lora.ActiveEngine (audited DP-LoRA: global clip C, sigma*C noise, legacy Adam).
L-H32:         ActiveEngine core + shared-A tail, product clipping C*sqrt(.99) / 0.1C as in
               phase16_engine.PluginEngine.
"""
import math
from types import SimpleNamespace
import torch

from settings import ROOT
from h32_reference import Adam
from long_engine import clipped_query as r1_query, noise_scales
from dp_lora import ActiveEngine
from phase16_engine import clipped_query as plugin_query, CoreStreams
from phase18_model import GPT2Carrier, install_lora, install_h32, inventory, WORD, COORDINATES
from phase18_spec import core_rate, tail_rate, METHODS


class R1Engine:
    def __init__(self, net, row, loss_fn):
        self.model, self.row, self.method = net, row, row['method']
        self.arm = {'R1-H32': 'H32', 'R1-Ew': 'Ew', 'R1-F': 'F'}[self.method]   # Ew: G12, clipped and noised like the H32 tail
        self.rule = 'F' if self.arm == 'F' else 'H32'
        self.sigma, self.divisor = float(row['sigma']), int(row['divisor'])
        if self.sigma > 0:
            self.core_noise, self.tail_noise = noise_scales(self.rule, self.sigma)
        elif self.sigma == 0 and row.get('nonprivate'):   # G12b 2026-11-28: non-private reference, clipping kept, no noise
            self.core_noise, self.tail_noise = 0., (None if self.arm == 'F' else 0.)
        else:
            raise ValueError('sigma = 0 only for declared non-private rows')
        self.carrier = GPT2Carrier(net, row['seed'], self.arm, tail_scale=row['tail_scale'] if self.arm != 'F' else 1.,
                                   geometry_dir=ROOT / row['geometry_dir'], loss_fn=loss_fn)
        self.optimizer = Adam(self.carrier, core_rate(row, 1), tail_rate(row, 1), divisor=self.divisor)
        self.mask = self.carrier.tail_mask; self.device = self.mask.device
        self.total_coordinates = int(self.mask.numel()); self.tail_size = int(self.mask.sum())
        self.core_coordinates = self.total_coordinates - self.tail_size
        self.active = list(self.carrier.active); self.sums = None; self.step_count = 0

    def begin_step(self):
        if self.sums is not None:
            raise RuntimeError('Uncommitted step')
        self.carrier.check_frozen(); step = self.step_count + 1
        self.optimizer.rates[False] = core_rate(self.row, step)
        self.optimizer.rates[True] = tail_rate(self.row, step) or core_rate(self.row, step)
        self.sums = torch.zeros(self.total_coordinates, device=self.device, dtype=torch.float64)

    def accumulate(self, record, dropout_seed):
        torch.manual_seed(int(dropout_seed))
        raw = self.carrier.raw_gradient(record)
        self.sums.add_(r1_query(raw, self.mask, self.rule, self.carrier.tail_scale))

    @torch.no_grad()
    def finish_step(self, streams):
        self.carrier.check_frozen()
        for tail, std in [(False, self.core_noise), (True, self.tail_noise)]:
            if std is None:
                continue
            mask = self.mask if tail else ~self.mask
            if std > 0:
                self.sums[mask] += streams.noise((int(mask.sum()),), self.device, std, tail=tail)
            self.optimizer.update(self.sums, tail=tail, divisor=self.divisor)
        self.sums = None; self.step_count += 1; self.carrier.check_frozen()
        if self.optimizer.state[False]['count'] != self.step_count or \
                self.optimizer.state[True]['count'] != (self.step_count if self.arm != 'F' else 0):
            raise RuntimeError('Optimizer clock')
        return dict(gaussian_events=1, divisor=self.divisor, learning_rate=self.optimizer.rates[False],
                    tail_learning_rate=self.optimizer.rates[True] if self.arm != 'F' else None,
                    noise_core=self.core_noise, noise_tail=self.tail_noise, clipping='product_ball' if self.arm != 'F' else 'global',
                    protected_coordinates=self.total_coordinates, tail_coordinates=self.tail_size)

    def check_frozen(self):
        self.carrier.check_frozen()

    def manifest(self):
        return self.carrier.manifest()


class LoRAEngine:
    def __init__(self, net, row, loss_fn):
        self.model, self.row, self.method = net, row, row['method']
        self.sigma, self.divisor, self.C = float(row['sigma']), int(row['divisor']), float(row['C'])
        self.loss_fn = loss_fn
        install_lora(net, row['seed'])
        self.engine = ActiveEngine(net, loss_fn); self.engine.clip = self.C
        self.grouped = self.method == 'L-H32'
        self.device = self.engine.device; self.tail_sum = None
        if self.grouped:
            base = net.transformer.wte.weight
            a, projector = install_h32(net, ROOT / row['geometry_dir'])
            block = dict(name=WORD, parameter=a, tail=True, start=0, end=32, shape=(8, 4), projected=False,
                         actual_parameter_name=COORDINATES)
            self.carrier = SimpleNamespace(model=net, blocks=[block], projectors={}, device=self.device,
                                           tail_mask=torch.ones(32, device=self.device, dtype=torch.bool))
            self.tail_optimizer = Adam(self.carrier, core_rate(row, 1), tail_rate(row, 1), divisor=self.divisor)
            self.tail_size = 32; self.active = list(self.engine.active) + [a]
            self.total_coordinates = self.engine.total_coordinates + 32
            self.mask = torch.zeros(self.total_coordinates, device=self.device, dtype=torch.bool); self.mask[-32:] = True
        else:
            self.tail_size = 0; self.active = list(self.engine.active); self.total_coordinates = self.engine.total_coordinates
        self.core_coordinates = self.total_coordinates - self.tail_size
        self.frozen = {n: p._version for n, p in net.named_parameters() if not p.requires_grad}
        self.frozen.update({n: b._version for n, b in net.named_buffers()})
        actual = {id(p) for p in net.parameters() if p.requires_grad}
        if actual != {id(p) for p in self.active}:
            raise RuntimeError('LoRA active inventory differs')

    @property
    def step_count(self):
        return self.engine.step_count

    def check_frozen(self):
        cur = dict(self.model.named_parameters()); cur.update(dict(self.model.named_buffers()))
        if any(cur[n]._version != v for n, v in self.frozen.items()):
            raise RuntimeError('Frozen GPT-2 parameter modified')

    def begin_step(self):
        self.check_frozen(); step = self.step_count + 1
        self.engine.lr = core_rate(self.row, step); self.engine.begin_step()
        if self.grouped:
            if self.tail_sum is not None:
                raise RuntimeError('Uncommitted tail query')
            self.tail_optimizer.rates[True] = tail_rate(self.row, step)
            self.tail_sum = torch.zeros(32, device=self.device, dtype=torch.float64)

    def accumulate(self, record, dropout_seed):
        torch.manual_seed(int(dropout_seed))
        if not self.grouped:
            self.engine.accumulate(record); return
        loss = self.loss_fn(self.model, record)
        raw = torch.autograd.grad(loss, self.active, allow_unused=False)
        vector = torch.empty(self.total_coordinates, device=self.device, dtype=torch.float32); offset = 0
        for block, g in zip(self.engine.blocks, raw[:-1]):
            v = self.engine._project(g.detach(), block).reshape(-1); vector[offset:offset + v.numel()] = v; offset += v.numel()
        if offset != self.core_coordinates or raw[-1].numel() != 32:
            raise RuntimeError('Gradient routing inventory')
        vector[offset:] = raw[-1].detach().reshape(-1); del raw, loss
        query = plugin_query(vector, self.mask, self.row['tail_scale'], self.C); offset = 0
        for block, destination in zip(self.engine.blocks, self.engine.sums):
            size = block['numel']; destination.add_(query[offset:offset + size].view(block['shape'])); offset += size
        self.tail_sum.add_(query[offset:]); self.engine.record_count += 1

    @torch.no_grad()
    def finish_step(self, streams):
        self.check_frozen()
        info = self.engine.finish_step(CoreStreams(streams) if self.grouped else streams, self.sigma, self.divisor)
        if self.grouped:
            self.tail_sum.add_(streams.noise((32,), self.device, self.sigma * self.C, tail=True))
            self.tail_optimizer.update(self.tail_sum, tail=True, divisor=self.divisor); self.tail_sum = None
            if self.tail_optimizer.state[True]['count'] != self.step_count:
                raise RuntimeError('Tail clock')
        self.check_frozen()
        info.update(gaussian_events=1, divisor=self.divisor, learning_rate=self.engine.lr,
                    tail_learning_rate=self.tail_optimizer.rates[True] if self.grouped else None,
                    clipping='product_ball' if self.grouped else 'global', protected_coordinates=self.total_coordinates,
                    tail_coordinates=self.tail_size)
        return info

    def manifest(self):
        return self.engine.manifest() + ([dict(name=WORD, actual_parameter_name=COORDINATES, numel=32, tail=True,
                                                public_scale=self.row['tail_scale'])] if self.grouped else [])


EXPECTED = {'R1-F': 'R1_core', 'R1-H32': 'R1_H32', 'R1-Ew': 'R1_Ew', 'L-F': 'LoRA', 'L-H32': 'LoRA_H32'}


def build(net, row, loss_fn):
    if row['method'] not in METHODS:
        raise ValueError(row['method'])
    expected = inventory(net)[EXPECTED[row['method']]]
    worker = (R1Engine if row['method'].startswith('R1') else LoRAEngine)(net, row, loss_fn)
    if worker.total_coordinates != expected:
        raise RuntimeError(f"DP coordinate count {worker.total_coordinates} != {expected}")
    worker.parameter_coordinates = sum(p.numel() for p in worker.active)
    return worker


def trainable_state(net):
    return {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}
