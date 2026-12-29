"""Claude goal mode: extend the H32/F core with extra public-structure coordinates.

core_extra:
  none    -> identical to phase24/25 engine (regression target)
  lng     -> + all 26 LayerNorm gain vectors (26*768 = 19,968 full coordinates)
  head    -> + rank-1 fixed random projection of lm_head.dense.weight (768 coords; projector
             already generated from the same seed stream, previously frozen/omitted)
  lnghead -> both
The new coordinates join the CORE group: same per-record joint clipping (<= C), same sigma*C
Gaussian noise, same Adam and learning rate. No new privacy mechanism, one query per record.
"""
import math,torch
from phase24_engine import Engine as Base
from breadth_engine import BiasRateAdam
LN_NAMES=(['roberta.embeddings.LayerNorm.weight']
 +[f'roberta.encoder.layer.{i}.{s}.LayerNorm.weight' for i in range(12) for s in ('attention.output','output')]
 +['lm_head.layer_norm.weight'])
EXTRA={'none':0,'lng':26*768,'head':768,'lnghead':27*768,'lr1':72*768}
class Engine(Base):
 def __init__(self,net,row,loss_fn):
  super().__init__(net,row,loss_fn)
  sched=row.get('schedule')
  if sched:  # G0/G1: historical lr_contract schedules C0-C3 (x1, x.5, x.25, linear to .1): core and tail rates both x m(t), set at the start of every logical step
   if sched.get('candidate') not in ('C0','C1','C2','C3'):raise ValueError('Undeclared schedule')
   self.lr_row=dict(learning_rate=row['learning_rate'],tail_learning_rate=row['tail_learning_rate'],candidate=sched['candidate'],schedule=sched,steps=row.get('planned_horizon',row['steps']),scale_tail_learning_rate=True)  # horizon = planned horizon (equals steps in real runs)
  extra=row.get('core_extra','none');assert extra in EXTRA or extra=='bitfit',extra
  self.core_extra=extra;self.base_core_coordinates=self.core_coordinates
  if extra=='bitfit':self._bitfit(net,row);self.core_refresh=0;self.refresh_log=[];return
  self.core_refresh=int(row.get('core_refresh',0) or 0);self.refresh_log=[]
  if self.core_refresh:
   if self.arm!='F' or self.core_refresh<1:raise ValueError('core_refresh first validated with F')
   self.refresh_gen=torch.Generator().manual_seed(30000+int(row['seed']))  # public, data-independent seed stream
  if extra=='none':return
  if extra=='lr1':
   if self.arm not in ('F','H32') or self.core_refresh:raise ValueError('lr1 validated with F and H32 (implicit 8x4 tail), no refresh')
   from goal_lr1 import install;install(self,row);return
  if self.arm!='F':raise ValueError('core_extra first validated with frozen vocabulary (F)')
  c=self.carrier;actual=dict(net.named_parameters());add=[]
  if extra in ('lng','lnghead'):
   for n in LN_NAMES:p=actual[n];assert p.ndim==1;add.append(dict(name=n,parameter=p,tail=False,projected=False,shape=tuple(p.shape)))
  if extra in ('head','lnghead'):
   n='lm_head.dense.weight';p=actual[n];assert n in c.projectors and p.shape==(768,768)
   add.append(dict(name=n,parameter=p,tail=False,projected=True,shape=(max(p.shape),1)))
  names={b['name'] for b in c.blocks}
  for b in add:
   assert b['name'] not in names and not b['parameter'].requires_grad
   b['parameter'].requires_grad_(True);c.frozen_versions.pop(b['name'],None)
  c.blocks=c.blocks+add;offset=0
  for b in c.blocks:b['start']=offset;offset+=math.prod(b['shape']);b['end']=offset
  c.tail_mask=torch.zeros(offset,dtype=torch.bool,device=c.device)
  for b in c.blocks:
   if b['tail']:c.tail_mask[b['start']:b['end']]=True
  c.active_blocks=[b for b in c.blocks if b['parameter'].requires_grad];c.active=[b['parameter'] for b in c.active_blocks]
  assert len(c.active)==len(c.blocks) and len({id(p) for p in c.active})==len(c.active)
  self.optimizer=BiasRateAdam(c,row['learning_rate'],row['tail_learning_rate'],self.divisor,row.get('bias_lr_multiplier',1.))
  self.mask=c.tail_mask;self.total_coordinates=self.mask.numel();self.tail_size=int(self.mask.sum());self.core_coordinates=self.total_coordinates-self.tail_size
  self.parameter_coordinates=sum(p.numel() for p in c.active)
  if self.core_coordinates!=self.base_core_coordinates+EXTRA[extra]:raise RuntimeError('Extended inventory')
  if {id(p) for p in net.parameters() if p.requires_grad}!={id(p) for p in c.active}:raise RuntimeError('Unprotected active parameter')
 def _bitfit(self,net,row):
  """G0-5 DP-BiTFiT baseline: the F core minus the rank-1 coordinates of the 6L encoder linears = all biases only
  (incl. the tied output bias); vocabulary frozen. Same per-record clip (<= C), sigma*C noise and Adam as F."""
  if self.arm!='F' or row.get('core_refresh'):raise ValueError('DP-BiTFiT is defined with frozen vocabulary (F), no refresh')
  c=self.carrier;keep=[];cfg=net.config;L,h,i=int(cfg.num_hidden_layers),int(cfg.hidden_size),int(cfg.intermediate_size)
  for b in c.blocks:
   if b['projected'] and not b['tail']:
    b['parameter'].requires_grad_(False);c.frozen_versions[b['name']]=b['parameter']._version;continue
   keep.append(b)
  if len(c.blocks)-len(keep)!=6*L:raise RuntimeError('BiTFiT removed block count')
  c.blocks=keep;offset=0
  for b in c.blocks:b['start']=offset;offset+=math.prod(b['shape']);b['end']=offset
  c.tail_mask=torch.zeros(offset,dtype=torch.bool,device=c.device)
  c.active_blocks=list(c.blocks);c.active=[b['parameter'] for b in c.active_blocks]
  if any(b['projected'] or b['tail'] or b['parameter'].ndim!=1 for b in c.blocks):raise RuntimeError('BiTFiT keeps biases only')
  self.optimizer=BiasRateAdam(c,row['learning_rate'],row['tail_learning_rate'],self.divisor,row.get('bias_lr_multiplier',1.))
  self.mask=c.tail_mask;self.total_coordinates=self.mask.numel();self.tail_size=0;self.core_coordinates=self.total_coordinates
  self.parameter_coordinates=sum(p.numel() for p in c.active)
  if self.core_coordinates!=self.base_core_coordinates-L*(4*h+2*i) or self.parameter_coordinates!=self.core_coordinates:raise RuntimeError('BiTFiT inventory')  # base 153,945; large 323,673
  if {id(p) for p in net.parameters() if p.requires_grad}!={id(p) for p in c.active}:raise RuntimeError('Unprotected active parameter')
 def begin_step(self):
  if self.core_refresh and self.step_count>0 and self.step_count%self.core_refresh==0:self._refresh()
  if hasattr(self,'lr_row'):
   from phase19_engine import legacy6;legacy6.apply_logical_rate(self)
  super().begin_step()
 def finish_step(self,streams):
  info=super().finish_step(streams)
  if getattr(self,'last_lr1_stats',None) is not None:info=dict(info,**self.last_lr1_stats);self.last_lr1_stats=None  # diagnostics only
  return info
 def _refresh(self):
  """Draw fresh public random rank-1 directions for the 72 encoder linears (GRAPE-style refresh).
  Weights keep all past updates; Adam moments are kept (second moment is noise-dominated and
  direction-independent; first moment decays within ~3 steps at beta1=.9^4)."""
  from phase24_engine import core_names
  actual=dict(self.model.named_parameters())
  for n in core_names(int(self.model.config.num_hidden_layers)):
   obj=self.carrier.projectors[n];p=actual[n];shape=obj.proj_matrix.shape
   obj.update_seed(generator=self.refresh_gen);obj.generate(p.shape,p.dtype,p.device)
   if obj.proj_matrix.shape!=shape:raise RuntimeError('Refresh changed projector shape')
  self.refresh_log.append(self.step_count)
 def manifest(self):
  m=super().manifest();m['core_extra']=self.core_extra;m['p_lr_multiplier']=self.row.get('p_lr_multiplier');m['p_normalize']=bool(self.row.get('p_normalize',False));m['core_refresh']=self.core_refresh;m['core_coordinates']=self.core_coordinates;return m
def build(net,row,loss_fn):return Engine(net,row,loss_fn)
