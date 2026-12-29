"""Generalise the audited plugin context and fixed divisor; retain its DP/Adam implementation."""
import math
import torch
from baseline_engine import BaselineEngine
from dp_lora import install as install_lora, ActiveEngine
from h32_reference import Adam
from implicit_carrier_adapter import WORD
from phase16_engine import PluginEngine, tail_carrier
from phase16_spec import grouped
from phase16_tasks import loss_fn
from full_spec import validate_engine


class TailAdam(Adam):
    def __init__(self, carrier, core_lr, tail_lr, divisor):
        self.carrier = carrier
        if not isinstance(divisor, int) or divisor <= 0:
            raise ValueError('Positive fixed divisor required')
        self.divisor = divisor
        self.rates = {False: float(core_lr), True: float(tail_lr)}
        if any(not math.isfinite(v) or v <= 0 for v in self.rates.values()):
            raise ValueError('Invalid learning rate')
        self.state = {}
        for tail in (False, True):
            length = int((carrier.tail_mask if tail else ~carrier.tail_mask).sum())
            self.state[tail] = dict(first=torch.zeros(length, device=carrier.device),
                                   second=torch.zeros(length, device=carrier.device), count=0)


class Engine(PluginEngine):
    def __init__(self, net, row):
        validate_engine(row)
        self.model, self.row, self.method = net, row, row['method']
        self.sigma, self.divisor, self.C = row['sigma'], row['divisor'], row['C']
        self.CC, self.CT = self.C * math.sqrt(.99), self.C * .1
        self.loss_fn = loss_fn(row['task'])
        if self.method.startswith('G-'):
            self.engine = BaselineEngine(net, 'DP_GRAPE', row['seed'], rank=16,
                lr=row['learning_rate'], betas=(.9 ** 4, .999 ** 4), eps=1e-8, clip=self.C,
                loss_fn=self.loss_fn, accumulation_dtype=torch.float64,
                public_diagnostics=False, adam_convention='legacy', refresh_every=100)
            if self.method == 'G-H32':
                self.engine.blocks = [b for b in self.engine.blocks if b['name'] != WORD]
                net.roberta.embeddings.word_embeddings.weight.requires_grad_(False)
                self.engine.active = [b['parameter'] for b in self.engine.blocks]
                self.engine.total_coordinates = sum(b['numel'] for b in self.engine.blocks)
                self.engine.parameter_coordinates = sum(p.numel() for p in self.engine.active)
        else:
            install_lora(net, row['seed'])
            self.engine = ActiveEngine(net, self.loss_fn)
            self.engine.lr = row['learning_rate']
            self.engine.clip = self.C
        self.device = self.engine.device
        self.carrier = self.tail_optimizer = self.tail_sum = None
        if grouped(self.method):
            self.carrier = tail_carrier(net, self.method, row['geometry_dir'])
            self.tail_optimizer = TailAdam(self.carrier, row['learning_rate'], row['tail_learning_rate'], self.divisor)
            self.tail_size = int(self.carrier.tail_mask.numel())
            self.active = list(self.engine.active) + self.carrier.active
            self.total_coordinates = self.engine.total_coordinates + self.tail_size
            self.mask = torch.zeros(self.total_coordinates, device=self.device, dtype=torch.bool)
            self.mask[-self.tail_size:] = True
        else:
            self.tail_size = net.roberta.embeddings.word_embeddings.weight.numel() if self.method == 'G-Ew' else 0
            self.active = list(self.engine.active)
            self.total_coordinates = self.engine.total_coordinates
        self.parameter_coordinates = sum(p.numel() for p in self.active)
        self.core_coordinates = self.total_coordinates - self.tail_size
        self.frozen_versions = {n: p._version for n, p in net.named_parameters() if not p.requires_grad}
        self.buffer_versions = {n: p._version for n, p in net.named_buffers()}
        self._validate_active_inventory(False)

    def begin_step(self):
        self.check_frozen()
        self.logical_step = self.step_count + 1
        self.current_lr = self.row['learning_rate']
        self.current_tail_lr = self.row['tail_learning_rate'] if grouped(self.method) else self.current_lr if self.method == 'G-Ew' else None
        self.engine.lr = self.current_lr
        self.engine.begin_step()
        if grouped(self.method):
            if self.tail_sum is not None:
                raise RuntimeError('Uncommitted tail query')
            self.tail_optimizer.rates[True] = self.current_tail_lr
            self.tail_sum = torch.zeros(self.tail_size, device=self.device, dtype=torch.float64)

