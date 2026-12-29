"""Breadth engine: fixed public geometry/gains, compact contrasts, input gain, BC10.

Derived from the backed-up public exploration engine. All choices fixed before each run, one joint query.

At alpha=.1 defaults F/H32 use phase19 query/optimizer bitwise; Ew uses the
audited phase10 FP32 per-record clipping, including C=10. New geometries change
only Q/R; centered variants couple an output bias correction to the same A.
"""
import importlib.util,math,types
import torch
from torch.nn import functional as F
from settings import ROOT
from h32_reference import Carrier,Adam
from phase19_engine import Engine as BaseEngine,RankCarrier,clipped_query
from phase17_engine import convert,OUT
from implicit_carrier_adapter import COORDINATES,LEFT,RIGHT

spec=importlib.util.spec_from_file_location('phase10_h32_reference',ROOT/'code/legacy/phase10_h32_reference.py')
phase10=importlib.util.module_from_spec(spec);spec.loader.exec_module(phase10)

def expected_core(config):
    """G0: all biases + one rank-1 coordinate vector per encoder linear (roberta-base 264,537; roberta-large 618,585)."""
    h,i,L,v=int(config.hidden_size),int(config.intermediate_size),int(config.num_hidden_layers),int(config.vocab_size)
    return L*(11*h+3*i)+3*h+v

class BiasRateAdam(Adam):
    """Same equations, with one public multiplier on existing output bias LR."""
    def __init__(self,carrier,core_lr,tail_lr,divisor,bias_multiplier):
        super().__init__(carrier,core_lr,tail_lr,divisor);self.bias_multiplier=float(bias_multiplier)
        if not math.isfinite(self.bias_multiplier) or self.bias_multiplier<=0:raise ValueError('Invalid bias LR')
    @torch.no_grad()
    def update(self,query,*,tail,divisor=256):
        if self.bias_multiplier==1 or tail:return super().update(query,tail=tail,divisor=divisor)
        c=self.carrier
        if query.shape!=c.tail_mask.shape or divisor!=self.divisor:raise ValueError('Query/divisor')
        value=(query[~c.tail_mask]/divisor).float()
        if not value.numel() or not torch.isfinite(value).all():raise RuntimeError('Invalid query')
        s=self.state[False];s['count']+=1;b1,b2=.9**4,.999**4
        s['first'].mul_(b1).add_(value,alpha=1-b1);s['second'].mul_(b2).addcmul_(value,value,value=1-b2)
        step=self.rates[False]*math.sqrt(1-b2**s['count'])/(1-b1**s['count']);direction=s['first']/(s['second'].sqrt()+1e-8);cursor=0
        for b in c.blocks:
            if b['tail']:continue
            length=b['end']-b['start'];d=direction[cursor:cursor+length].reshape(b['shape']);cursor+=length
            if b['projected']:
                d=c.projectors[b['name']].project_back(d)
                if d.shape!=b['parameter'].shape:d=d.t()
            if not b['parameter'].requires_grad:raise RuntimeError('Frozen update')
            multiplier=self.bias_multiplier if b['parameter'] is c.model.lm_head.bias else 1.
            b['parameter'].add_(d,alpha=-step*multiplier)
        if cursor!=value.numel():raise RuntimeError('Optimizer inventory mismatch')
        return dict(optimizer_group_step=s['count'],learning_rate=self.rates[False],betas=[b1,b2])

def grouped_query(raw,mask,method,scale,C,alpha):
    if not 0<alpha<1 or not math.isfinite(C) or C<=0:raise ValueError('Public caps')
    if method in ('F','H32') and alpha==.1:return clipped_query(raw,mask,method,scale,C)
    # Preserve original Ew FP32 behavior; other geometries accumulate/clip FP64.
    value=raw.clone() if method=='Ew' else raw.double()
    if not torch.isfinite(value).all():raise RuntimeError('Nonfinite record gradient')
    if method!='F':value[mask]*=scale
    margin=8*torch.finfo(value.dtype).eps
    corecap=C if method=='F' else (.5*math.sqrt(.99))*(C/.5) if alpha==.1 else C*math.sqrt(1-alpha**2)
    tailcap=.05*(C/.5) if alpha==.1 else alpha*C
    for m,cap in ((~mask,corecap),(mask,tailcap)):
        if not bool(m.any()):continue
        p=value[m];value[m]=p*min(1.,cap*(1-margin)/max(float(p.double().norm()),1e-30))
    if not torch.isfinite(value).all() or float(value.double().norm())>C:raise RuntimeError('Joint sensitivity bound')
    return value.double()

class Engine(BaseEngine):
    def __init__(self,net,row,loss_fn):
        self.model,self.row,self.method=net,row,row['method'];self.C=float(row['C']);self.sigma=float(row['sigma']);self.divisor=int(row['divisor']);self.alpha=float(row.get('tail_budget_fraction',.1))
        self.arm='F' if self.method=='F' else 'Ew' if self.method=='Ew' else 'H32'
        if self.method not in ('F','Ew','H32','R2','RC','OC','RK'):raise ValueError(self.method)
        self.core_noise=self.sigma*self.C;self.tail_noise=None if self.arm=='F' else self.sigma*self.C
        geom=ROOT/row['geometry_dir']
        if self.arm=='Ew':
            self.carrier=phase10.Carrier(net,row['seed'],'Ew',tail_scale=row['tail_scale'],geometry_dir=geom,dynamic_inventory=True,loss_fn=loss_fn,clip=self.C)
        else:
            self.carrier=RankCarrier(net,row['seed'],self.arm,k=int(row.get('k',8)),r=4,tail_scale=row['tail_scale'] or 1.,geometry_dir=geom,q_file='public_left_q8.pt',r_file='public_right_r4.pt',loss_fn=loss_fn)
        if self.arm=='H32' and (geom/'public_right_gains.pt').exists():
            gains=torch.load(geom/'public_right_gains.pt',map_location='cpu',weights_only=True).to(getattr(net,RIGHT))
            if gains.shape!=(4,) or not torch.isfinite(gains).all() or (gains<=0).any():raise ValueError('Invalid public gains')
            getattr(net,RIGHT).mul_(gains)
            self.carrier.implicit_word_info['public_right_gains']=gains.cpu().tolist()
        gain=float(row.get('input_gain',1.))
        if gain!=1.:
            if self.arm!='H32' or row.get('route')!='shared' or not 0<=gain<=1:raise ValueError('Input gain')
            def embedding_forward(module,ids):
                original=F.embedding(ids,module.weight,padding_idx=module.padding_idx)
                residual=(F.embedding(ids,getattr(net,LEFT))@getattr(net,COORDINATES))@getattr(net,RIGHT).T
                if module.padding_idx is not None:residual=torch.where(ids.eq(module.padding_idx).unsqueeze(-1),residual.detach(),residual)
                return original+gain*residual
            net.roberta.embeddings.word_embeddings.forward=types.MethodType(embedding_forward,net.roberta.embeddings.word_embeddings)
            self.carrier.implicit_word_info['input_gain']=gain
        if row.get('route','shared')=='output':
            if self.arm!='H32':raise ValueError('Output-only is a separate low-dimensional parameterization')
            convert(self.carrier,'O')
        if row.get('center_output',False):
            if self.arm!='H32':raise ValueError('Centering defined for coefficient adapter')
            mean=torch.load(geom/'public_hidden_mean.pt',map_location='cpu',weights_only=True).to(net.lm_head.bias)
            net.register_buffer('phase20_public_hidden_mean',mean);name=OUT if row.get('route')=='output' else COORDINATES
            def decoder_forward(module,hidden):
                original=F.linear(hidden,module.weight,module.bias)
                residual=(((hidden-net.phase20_public_hidden_mean)@getattr(net,RIGHT))@getattr(net,name).T)@getattr(net,LEFT).T
                return original+residual
            net.lm_head.decoder.forward=types.MethodType(decoder_forward,net.lm_head.decoder)
        if self.arm=='H32' and (geom/'public_coefficient_transform.pt').exists():
            transform=torch.load(geom/'public_coefficient_transform.pt',map_location='cpu',weights_only=True).to(getattr(net,COORDINATES))
            count=getattr(net,COORDINATES).numel()
            if transform.shape!=(count,count) or not torch.isfinite(transform).all():raise ValueError('Public coefficient transform')
            net.register_buffer('breadth_coefficient_transform',transform)
            def coefficients():return (net.breadth_coefficient_transform@getattr(net,COORDINATES).flatten()).reshape_as(getattr(net,COORDINATES))
            def ef(module,ids):
                original=F.embedding(ids,module.weight,padding_idx=module.padding_idx)
                residual=(F.embedding(ids,getattr(net,LEFT))@coefficients())@getattr(net,RIGHT).T
                if module.padding_idx is not None:residual=torch.where(ids.eq(module.padding_idx).unsqueeze(-1),residual.detach(),residual)
                return original+float(row.get('input_gain',1.))*residual
            def df(module,hidden):
                h=hidden-net.phase20_public_hidden_mean if row.get('center_output') else hidden
                return F.linear(hidden,module.weight,module.bias)+((h@getattr(net,RIGHT))@coefficients().T)@getattr(net,LEFT).T
            net.roberta.embeddings.word_embeddings.forward=types.MethodType(ef,net.roberta.embeddings.word_embeddings)
            net.lm_head.decoder.forward=types.MethodType(df,net.lm_head.decoder)
            self.carrier.implicit_word_info['public_coefficient_transform']='A=reshape(W z); W fixed from public_basis'
        self.optimizer=BiasRateAdam(self.carrier,row['learning_rate'],row['tail_learning_rate'],self.divisor,row.get('bias_lr_multiplier',1.))
        if row.get('optimizer_variant','legacy')=='BC10':
            from breadth_optimizer import NoiseCorrectedAdam
            self.optimizer=NoiseCorrectedAdam(self.carrier,row['learning_rate'],row['tail_learning_rate'],self.divisor,row.get('bias_lr_multiplier',1.),self.sigma*self.C)
        elif row.get('optimizer_variant','legacy')=='M90':
            from breadth_momentum import LongerMomentumAdam
            self.optimizer=LongerMomentumAdam(self.carrier,row['learning_rate'],row['tail_learning_rate'],self.divisor,row.get('bias_lr_multiplier',1.))
        elif row.get('optimizer_variant','legacy')!='legacy':raise ValueError('Unknown optimizer')
        self.mask=self.carrier.tail_mask;self.device=self.mask.device;self.total_coordinates=self.mask.numel();self.tail_size=int(self.mask.sum());self.core_coordinates=self.total_coordinates-self.tail_size
        self.parameter_coordinates=sum(p.numel() for p in self.carrier.active);self.sums=None;self.step_count=0
        expect=0 if self.arm=='F' else net.roberta.embeddings.word_embeddings.weight.numel() if self.arm=='Ew' else int(row.get('k',8))*4
        if (self.core_coordinates,self.tail_size)!=(expected_core(net.config),expect):raise RuntimeError('Inventory mismatch')
        if {id(p) for p in net.parameters() if p.requires_grad}!={id(p) for p in self.carrier.active}:raise RuntimeError('Unprotected active parameter')
        if self.arm!='F' and not 0<self.alpha<1:raise ValueError('Tail budget')
    def record_query(self,record,dropout_seed):
        torch.manual_seed(int(dropout_seed));raw=self.carrier.raw_gradient(record)
        if self.arm=='Ew' and self.alpha==.1:return self.carrier.clip(raw).double()
        return grouped_query(raw,self.mask,self.arm,self.carrier.tail_scale,self.C,self.alpha)
    def trainable_state(self):raise RuntimeError('Full model checkpoints prohibited; use small_public_state')
    def small_public_state(self):
        return {n:p.detach().cpu().clone() for n,p in self.model.named_parameters() if p.requires_grad and (p.ndim==1 or n.startswith('tail_vocabulary_coordinates'))}

def build(net,row,loss_fn):return Engine(net,row,loss_fn)
