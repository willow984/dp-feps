"""Task-parameterized phase15 vocabulary plug-ins plus original DP-Adam; legacy files unchanged."""
import math
from pathlib import Path
from types import SimpleNamespace
import torch
from baseline_engine import BaselineEngine
from dp_lora import install as install_lora,ActiveEngine
from h32_reference import Adam as TailAdam
from implicit_carrier_adapter import install_implicit_word_tail,WORD,COORDINATES
from projectors import TensorProductProjector
from dual_privacy import ball
from phase16_tasks import loss_fn as task_loss
from fields import raw_view
from pubmed_v1.mlm import mlm_record_loss
from settings import ROOT
from phase16_spec import grouped,core_rate,tail_rate,coordinates,METHODS,validate_context

def clipped_query(raw,tail_mask,tail_scale,C):
 if C not in (.5,10.) or raw.shape!=tail_mask.shape or tail_mask.dtype!=torch.bool:raise ValueError('Grouped task query context')
 if not math.isfinite(tail_scale) or tail_scale<=0:raise ValueError('Public scale required')
 value=raw.double()
 value[~tail_mask]=ball(value[~tail_mask],C*math.sqrt(.99))
 value[tail_mask]=ball(value[tail_mask]*tail_scale,C*.1)
 if not bool(torch.isfinite(value).all()) or float(value.norm())>C:raise RuntimeError('Per-record norm exceeds task sensitivity')
 return value

def fingerprint(net):
 from phase13_integrity import tensor_hash
 return dict(parameters={n:tensor_hash(p) for n,p in net.named_parameters() if not p.requires_grad},
             buffers={n:tensor_hash(p) for n,p in net.named_buffers()})

def tail_carrier(net,method,geometry):
 base=net.roberta.embeddings.word_embeddings.weight
 if base is not net.lm_head.decoder.weight or net.lm_head.bias is not net.lm_head.decoder.bias:raise RuntimeError('Shared parameter aliases broken')
 base.requires_grad_(True)
 shape=(8,4) if method.endswith('H32') else tuple(base.shape)
 block=dict(name=WORD,parameter=base,tail=True,start=0,end=math.prod(shape),shape=shape,projected=method.endswith('H32'))
 c=SimpleNamespace(model=net,blocks=[block],projectors={},frozen_versions={},device=base.device,
                   tail_mask=torch.ones(math.prod(shape),device=base.device,dtype=torch.bool))
 if method.endswith('H32'):
  d=Path(geometry);d=d if d.is_absolute() else ROOT/d
  q=torch.load(d/'public_left_q8.pt',map_location='cpu',weights_only=True)
  r=torch.load(d/'public_right_r4.pt',map_location='cpu',weights_only=True)
  c.projectors[WORD]=TensorProductProjector(q,r)
  c.implicit_word_info=install_implicit_word_tail(c)
 else:c.active_blocks=[block];c.active=[base]
 return c

class CoreStreams:
 def __init__(self,streams):self.streams=streams
 def noise(self,shape,device,std,tail=False):return self.streams.noise(shape,device,std,tail=False)

class PluginEngine:
 def __init__(self,net,row,loss_fn=None,*,test_inventory=False):
  if row['method'] not in METHODS+('DP-Adam',):raise ValueError('Undeclared method')
  self.model=net;self.row=row;self.method=row['method'];self.sigma=float(row['sigma']);self.divisor=row['divisor']
  validate_context(row);self.C=row['C'];self.CC=self.C*math.sqrt(.99);self.CT=self.C*.1
  self.loss_fn=loss_fn or task_loss(row['task'])
  if self.method.startswith('G-') or self.method.startswith('DP-Adam'):   # Claude 2026-11-18: DP-Adam-H32 uses the DP-Adam core
   self.engine=BaselineEngine(net,'DP_ADAM' if self.method.startswith('DP-Adam') else 'DP_GRAPE',row['seed'],rank=16,lr=core_rate(row,1),betas=(.9**4,.999**4),
     eps=1e-8,clip=self.C,loss_fn=self.loss_fn,accumulation_dtype=torch.float64,public_diagnostics=False,
     adam_convention='legacy',refresh_every=0 if self.method.startswith('DP-Adam') else 100)
   if self.method in ('G-F','G-H32','DP-Adam-H32'):
    self.engine.blocks=[b for b in self.engine.blocks if b['name']!=WORD]
    net.roberta.embeddings.word_embeddings.weight.requires_grad_(False)
    self.engine.active=[b['parameter'] for b in self.engine.blocks]
    self.engine.total_coordinates=sum(b['numel'] for b in self.engine.blocks)
    self.engine.parameter_coordinates=sum(p.numel() for p in self.engine.active)
  else:
   install_lora(net,row['seed']);self.engine=ActiveEngine(net,self.loss_fn);self.engine.clip=self.C
  self.device=self.engine.device;self.carrier=None;self.tail_optimizer=None;self.tail_sum=None
  if grouped(self.method):
   self.carrier=tail_carrier(net,self.method,row['geometry_dir'])
   self.tail_optimizer=TailAdam(self.carrier,core_rate(row,1),tail_rate(row,1),divisor=self.divisor)
   self.tail_size=int(self.carrier.tail_mask.numel())
   self.active=list(self.engine.active)+self.carrier.active
   self.total_coordinates=self.engine.total_coordinates+self.tail_size
   self.mask=torch.zeros(self.total_coordinates,device=self.device,dtype=torch.bool);self.mask[-self.tail_size:]=True
  else:
   self.tail_size=net.roberta.embeddings.word_embeddings.weight.numel() if self.method in ('G-Ew','DP-Adam') else 0
   self.active=list(self.engine.active);self.total_coordinates=self.engine.total_coordinates
  self.parameter_coordinates=sum(p.numel() for p in self.active)
  self.core_coordinates=self.total_coordinates-self.tail_size
  self.frozen_versions={n:p._version for n,p in net.named_parameters() if not p.requires_grad}
  self.buffer_versions={n:p._version for n,p in net.named_buffers()}
  self._validate_active_inventory(test_inventory)

 def _validate_active_inventory(self,test):
  actual={id(p) for p in self.model.parameters() if p.requires_grad}
  if actual!={id(p) for p in self.active} or len(actual)!=len(self.active):raise RuntimeError('Uncovered/duplicate active parameters')
  if self.method.startswith('L-'):
   adapters=[(n,p) for n,p in self.model.named_parameters() if n.endswith(('.lora_A','.lora_B'))]
   expected=4*int(self.model.config.num_hidden_layers)*int(self.model.config.hidden_size)*8
   if len(adapters)!=4*self.model.config.num_hidden_layers or sum(p.numel() for n,p in adapters)!=expected:raise RuntimeError('Query/value rank8 inventory changed')
   for n,p in self.model.named_parameters():
    if p.requires_grad and not (n.endswith(('.lora_A','.lora_B')) or n==(COORDINATES if self.method=='L-H32' else WORD if self.method=='L-Ew' else '')):raise RuntimeError('Unexpected active LoRA parameter '+n)
  if not test and (self.core_coordinates,self.tail_size,self.total_coordinates)!=coordinates(self.row['unit'],self.method):raise RuntimeError('DP coordinate inventory mismatch')
  if self.method.endswith('H32') and (self.tail_size!=32 or self.model.roberta.embeddings.word_embeddings.weight.requires_grad):raise RuntimeError('H32 activation')
  if self.method.endswith('-F') and self.model.roberta.embeddings.word_embeddings.weight.requires_grad:raise RuntimeError('Frozen vocabulary changed')

 @property
 def step_count(self):return self.engine.step_count
 def check_frozen(self):
  current=dict(self.model.named_parameters());buffers=dict(self.model.named_buffers())
  if any(current[n]._version!=v for n,v in self.frozen_versions.items()):raise RuntimeError('Frozen parameter modified')
  if any(buffers[n]._version!=v for n,v in self.buffer_versions.items()):raise RuntimeError('Frozen buffer modified')
 def after_reload(self):
  self.frozen_versions={n:p._version for n,p in self.model.named_parameters() if not p.requires_grad}
  self.buffer_versions={n:p._version for n,p in self.model.named_buffers()};self.check_frozen()
 def manifest(self):
  blocks=self.engine.manifest()
  if grouped(self.method):
   blocks.append(dict(name=WORD,actual_parameter_name=COORDINATES if self.method.endswith('H32') else WORD,
     shape=list(self.carrier.blocks[0]['shape']),numel=self.tail_size,projected=False,tail=True,
     public_scale=self.row['tail_scale'],requires_grad=True,shared_two_routes=True))
  return blocks
 def begin_step(self):
  self.check_frozen();self.logical_step=self.step_count+1
  self.current_lr=core_rate(self.row,self.logical_step);self.current_tail_lr=tail_rate(self.row,self.logical_step)
  self.engine.lr=self.current_lr;self.engine.begin_step()
  if grouped(self.method):
   if self.tail_sum is not None:raise RuntimeError('Uncommitted tail query')
   self.tail_optimizer.rates[True]=self.current_tail_lr
   self.tail_sum=torch.zeros(self.tail_size,device=self.device,dtype=torch.float64)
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

def build(net,row,loss_fn=None):return PluginEngine(net,row,loss_fn)
