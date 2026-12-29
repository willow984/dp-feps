"""Native fixed query/value LoRA with per-record joint clipping and secure DP noise.

The DP update reuses the audited baseline accumulation/Adam equations but does
not call its parameter-activation constructor: every pretrained tensor stays frozen.
"""
import math
import torch
from torch import nn
from baseline_engine import BaselineEngine
from long_engine import apply_logical_rate,rate_event

class LoRALinear(nn.Module):
    def __init__(self,base,rank=8,alpha=16):
        super().__init__();self.base=base;self.rank=rank;self.alpha=alpha
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=base.weight.dtype))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
        for p in self.base.parameters():p.requires_grad_(False)
    def forward(self,x):
        return self.base(x)+(x@self.lora_A.T@self.lora_B.T)*(self.alpha/self.rank)

def install(net,seed):
    for p in net.parameters():p.requires_grad_(False);p.grad=None
    # Public initialization stream; never used for Poisson sampling/DP noise.
    with torch.random.fork_rng(devices=[next(net.parameters()).device] if next(net.parameters()).is_cuda else []):
        torch.manual_seed(20000+int(seed))
        for layer in net.roberta.encoder.layer:
            for name in ('query','value'):
                base=getattr(layer.attention.self,name)
                if not isinstance(base,nn.Linear):raise RuntimeError('Adapter target is not an original Linear')
                setattr(layer.attention.self,name,LoRALinear(base))
    return net

class ActiveEngine(BaselineEngine):
    def __init__(self,net,loss_fn):
        # Initialize exactly the nonprojected audited DP-Adam engine state on
        # the adapter parameter inventory, without enabling pretrained weights.
        self.model=net;self.method='DP_ADAM';self.rank=8;self.seed=0
        self.lr=.001;self.betas=(.9**4,.999**4);self.eps=1e-8;self.clip=.5;self.loss_fn=loss_fn
        self.accumulation_dtype=torch.float64;self.adam_convention='legacy';self.public_diagnostics=False
        self.refresh_every=0;self.projection_generation=0;self._pending_projection_refreshed=False
        self._pending_reset_projected_blocks=0;self.blocks=[];self.state={};self.step_count=0
        self.record_count=0;self.sums=None;self._last_public_diagnostics=None
        self.excluded=[]
        for name,p in net.named_parameters():
            if not p.requires_grad:continue
            if not name.endswith(('.lora_A','.lora_B')):raise RuntimeError('Nonadapter parameter enabled in DP-LoRA')
            shape=tuple(p.shape)
            self.blocks.append(dict(name=name,parameter=p,aliases=[name],parameter_shape=shape,shape=shape,
                projected=False,projection=None,projection_axis=None,projection_seed=None,tail=False,numel=p.numel()))
        self.active=[b['parameter'] for b in self.blocks];self.device=next(net.parameters()).device
        self.total_coordinates=self.parameter_coordinates=sum(p.numel() for p in self.active)
        expected=4*int(net.config.num_hidden_layers)*int(net.config.hidden_size)*8
        if self.total_coordinates!=expected or len(self.active)!=4*int(net.config.num_hidden_layers):
            raise RuntimeError('LoRA query/value rank8 parameter inventory differs')

class LoRAEngine:
    def __init__(self,net,row,loss_fn):
        if loss_fn is None:raise ValueError('Explicit task loss required for DP-LoRA')
        self.model=install(net,row['seed']);self.method='DP_LORA';self.sigma=float(row['sigma'])
        self.lr_row=row;self.divisor=row['divisor'];self.engine=ActiveEngine(net,loss_fn)
        self.total_coordinates=self.engine.total_coordinates;self.parameter_coordinates=self.engine.parameter_coordinates
        self.device=self.engine.device
        self.frozen_versions={n:p._version for n,p in net.named_parameters() if not p.requires_grad}
    @property
    def step_count(self):return self.engine.step_count
    def manifest(self):return self.engine.manifest()
    def check_frozen(self):
        actual=dict(self.model.named_parameters())
        if any(actual[n]._version!=v for n,v in self.frozen_versions.items()):raise RuntimeError('DP-LoRA pretrained weight changed')
    def begin_step(self):
        self.check_frozen();apply_logical_rate(self);self.engine.begin_step()
    def accumulate(self,record,dropout_seed):
        torch.manual_seed(int(dropout_seed));self.engine.accumulate(record)
    def finish_step(self,streams):
        info=self.engine.finish_step(streams,sigma=self.sigma,divisor=self.divisor)
        info['divisor']=self.divisor;info.update(rate_event(self));self.check_frozen();return info
    def after_reload(self):
        actual=dict(self.model.named_parameters());self.frozen_versions={n:actual[n]._version for n in self.frozen_versions};self.check_frozen()
