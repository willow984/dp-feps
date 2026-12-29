"""Generalise the audited plugin context and fixed divisor; retain its DP/Adam implementation."""
import math
import torch
from baseline_engine import BaselineEngine
from h32_reference import Adam
from implicit_carrier_adapter import WORD, COORDINATES
from phase16_engine import PluginEngine, tail_carrier, clipped_query, CoreStreams
from full_spec import grouped, INVENTORY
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
        self.engine = BaselineEngine(net, 'DP_ADAM', row['seed'],
            lr=row['learning_rate'], betas=(.9 ** 4, .999 ** 4), eps=1e-8, clip=self.C,
            loss_fn=self.loss_fn, accumulation_dtype=torch.float64,
            public_diagnostics=False, adam_convention='legacy', refresh_every=0)
        if grouped(self.method):
            self.engine.blocks = [b for b in self.engine.blocks if b['name'] != WORD]
            net.roberta.embeddings.word_embeddings.weight.requires_grad_(False)
            self.engine.active = [b['parameter'] for b in self.engine.blocks]
            self.engine.total_coordinates = sum(b['numel'] for b in self.engine.blocks)
            self.engine.parameter_coordinates = sum(p.numel() for p in self.engine.active)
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
            self.tail_size = net.roberta.embeddings.word_embeddings.weight.numel() if self.method == 'A-Ew' else 0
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
        self.current_tail_lr = self.row['tail_learning_rate'] if grouped(self.method) else self.current_lr if self.method == 'A-Ew' else None
        self.engine.lr = self.current_lr
        self.engine.begin_step()
        if grouped(self.method):
            if self.tail_sum is not None:
                raise RuntimeError('Uncommitted tail query')
            self.tail_optimizer.rates[True] = self.current_tail_lr
            self.tail_sum = torch.zeros(self.tail_size, device=self.device, dtype=torch.float64)


    def _validate_active_inventory(self, test):
        actual = {id(p) for p in self.model.parameters() if p.requires_grad}
        if actual != {id(p) for p in self.active} or len(actual) != len(self.active):
            raise RuntimeError('Uncovered or duplicated active parameter')
        if (self.core_coordinates, self.tail_size) != INVENTORY[self.method]:
            raise RuntimeError('Full Adam parameter inventory differs')
        if any(b['projected'] for b in self.engine.blocks) or self.engine.refresh_every != 0:
            raise RuntimeError('DP-Adam must use original coordinates without refresh')
        if grouped(self.method) and self.model.roberta.embeddings.word_embeddings.weight.requires_grad:
            raise RuntimeError('H32 pretrained vocabulary must be frozen')

    def manifest(self):
      blocks=self.engine.manifest()
      if grouped(self.method):
       blocks.append(dict(name=WORD,actual_parameter_name=COORDINATES if self.method.endswith('H32') else WORD,
         shape=list(self.carrier.blocks[0]['shape']),numel=self.tail_size,projected=False,tail=True,
         public_scale=self.row['tail_scale'],requires_grad=True,shared_two_routes=True))
      return blocks

    def record_query(self,record,dropout_seed):
      if not grouped(self.method):raise ValueError('Grouped query only')
      torch.manual_seed(int(dropout_seed));loss=self.loss_fn(self.model,record)
      raw=torch.autograd.grad(loss,self.active,allow_unused=False)
      vector=torch.empty(self.total_coordinates,device=self.device,dtype=torch.float32);offset=0
      for block,g in zip(self.engine.blocks,raw[:-1]):
       value=self.engine._project(g.detach(),block).reshape(-1);vector[offset:offset+value.numel()]=value;offset+=value.numel()
      if offset!=self.core_coordinates or raw[-1].numel()!=self.tail_size:raise RuntimeError('Gradient routing inventory')
      vector[offset:]=raw[-1].detach().reshape(-1)
      del raw,loss
      return clipped_query(vector,self.mask,self.row['tail_scale'],self.C)

    def accumulate(self,record,dropout_seed):
      if self.engine.sums is None:raise RuntimeError('begin_step required')
      if not grouped(self.method):
       torch.manual_seed(int(dropout_seed));self.engine.accumulate(record);return
      query=self.record_query(record,dropout_seed);offset=0
      for block,destination in zip(self.engine.blocks,self.engine.sums):
       size=block['numel'];destination.add_(query[offset:offset+size].view(block['shape']));offset+=size
      self.tail_sum.add_(query[offset:]);self.engine.record_count+=1

    @torch.no_grad()
    def finish_step(self,streams):
      self.check_frozen()
      info=self.engine.finish_step(CoreStreams(streams) if grouped(self.method) else streams,self.sigma,self.divisor)
      if grouped(self.method):
       noise=streams.noise((self.tail_size,),self.device,self.sigma*self.C,tail=True)
       if noise.shape!=self.tail_sum.shape:raise RuntimeError('Tail noise shape')
       self.tail_sum.add_(noise);self.tail_optimizer.update(self.tail_sum,tail=True,divisor=self.divisor);self.tail_sum=None
       if self.tail_optimizer.state[True]['count']!=self.step_count:raise RuntimeError('Tail clock reset by core refresh')
      self.check_frozen()
      info.update(gaussian_events=1,divisor=self.divisor,lr_logical_step=self.logical_step,learning_rate=self.current_lr,
       tail_learning_rate=self.current_tail_lr,core_candidate=self.row['core_candidate'],tail_candidate=self.row['tail_candidate'],
       candidate=self.row['candidate'],schedule=self.row['schedule'],noise_core=self.sigma*self.C,
       noise_tail=self.sigma*self.C if self.tail_size else None,tail_coordinates=self.tail_size,
       clipping='product_ball' if grouped(self.method) else 'global',clip_C=self.C,
       core_clip_C=self.CC if grouped(self.method) else self.C,tail_clip_C=self.CT if grouped(self.method) else None,
       tail_optimizer_step=self.tail_optimizer.state[True]['count'] if grouped(self.method) else None,
       protected_coordinates=self.total_coordinates)
      return info
