"""K03: learnable rank-1 core (LoRA-1 on the 72 encoder linears, initialised from H32's fixed random direction).

For each core matrix W (m x n) with the original fixed projector P:
  right (P: 1 x n): W = W0 + d P,   dL/dd = G P^T (unchanged), dL/dP = d^T G   (n coords)
  left  (P: m x 1): W = W0 + P d^T, dL/dd = G^T P (unchanged), dL/dP = G d     (m coords)
d starts at 0 (so the P-gradient is 0 at step 1, as in LoRA). The P-coordinates join the CORE group:
one joint per-record clip (<= C), the same sigma*C Gaussian noise, the same Adam (optional public
P-learning-rate multiplier). W is rebuilt exactly as W0 + d P after every protected update.
D (row['p_normalize']=True): after each P update, P is rescaled to its initial norm |P0| (direction learnable,
length fixed). This is deterministic post-processing of the privatized update: sensitivity, clipping and noise are
unchanged. Every update also reports |P|/|P0|, cos(P, P0) and |d| (diagnostics only).
"""
import math,torch
from phase24_engine import Engine as Base,core_names
from breadth_engine import BiasRateAdam,expected_core

class LR1Adam(BiasRateAdam):
    def __init__(self,eng,core_lr,tail_lr,divisor,bias_multiplier,p_multiplier):
        super().__init__(eng.carrier,core_lr,tail_lr,divisor,bias_multiplier);self.eng=eng;self.p_multiplier=float(p_multiplier)
    @torch.no_grad()
    def update(self,query,*,tail,divisor=256):
        if tail:return super().update(query,tail=tail,divisor=divisor)
        c=self.carrier;e=self.eng
        if query.shape!=c.tail_mask.shape or divisor!=self.divisor:raise ValueError('Query/divisor')
        value=(query[~c.tail_mask]/divisor).float()
        if not torch.isfinite(value).all():raise RuntimeError('Invalid query')
        s=self.state[False];s['count']+=1;b1,b2=.9**4,.999**4
        s['first'].mul_(b1).add_(value,alpha=1-b1);s['second'].mul_(b2).addcmul_(value,value,value=1-b2)
        step=self.rates[False]*math.sqrt(1-b2**s['count'])/(1-b1**s['count']);direction=s['first']/(s['second'].sqrt()+1e-8);cursor=0
        for b in c.blocks:
            if b['tail']:continue
            L=b['end']-b['start'];d=direction[cursor:cursor+L];cursor+=L
            if b.get('lr1_p'):
                P=e.P[b['owner']];P.add_(d.reshape(P.shape).to(P.dtype),alpha=-step*self.p_multiplier)
                if e.p_normalize:P.mul_(e.P0norm[b['owner']]/P.norm().clamp_min(1e-30))  # D: deterministic post-processing keeps |P| = |P0|
            elif b['projected'] and b['name'] in e.core:
                e.dacc[b['name']].add_(d.to(e.dacc[b['name']].dtype),alpha=-step)
            elif b['projected']:raise RuntimeError('Unexpected projected block')
            else:
                multiplier=self.bias_multiplier if b['parameter'] is c.model.lm_head.bias else 1.
                b['parameter'].add_(d.reshape(b['shape']),alpha=-step*multiplier)
        if cursor!=value.numel():raise RuntimeError('Optimizer inventory mismatch')
        e.rebuild()
        ratio=torch.stack([e.P[n].norm()/e.P0norm[n] for n in e.P]);cos=torch.stack([(e.P[n]*e.P0[n]).sum()/(e.P[n].norm()*e.P0norm[n]).clamp_min(1e-30) for n in e.P]);dn=torch.stack([e.dacc[n].norm() for n in e.P])
        e.last_lr1_stats=dict(p_multiplier=self.p_multiplier,p_normalize=e.p_normalize,p_norm_ratio_mean=float(ratio.mean()),p_norm_ratio_max=float(ratio.max()),p_cos_init_mean=float(cos.mean()),p_cos_init_min=float(cos.min()),d_norm_mean=float(dn.mean()),d_norm_max=float(dn.max()))
        return dict(optimizer_group_step=s['count'],learning_rate=self.rates[False],betas=[b1,b2],p_multiplier=self.p_multiplier,p_normalize=e.p_normalize,
                    p_norm_ratio_mean=float(ratio.mean()),p_norm_ratio_max=float(ratio.max()),p_cos_init_mean=float(cos.mean()),p_cos_init_min=float(cos.min()),
                    d_norm_mean=float(dn.mean()),d_norm_max=float(dn.max()))

def install(eng,row):
    c=eng.carrier;net=eng.model;actual=dict(net.named_parameters());L=int(net.config.num_hidden_layers);eng.core=set(core_names(L))
    eng.W0={};eng.dacc={};eng.P={};eng.P0={};eng.P0norm={};pblocks=[]
    eng.p_normalize=bool(row.get('p_normalize',False))
    for b in c.blocks:
        if b['name'] not in eng.core:continue
        W=actual[b['name']];P=c.projectors[b['name']].proj_matrix
        assert b['projected'] and P.ndim==2 and 1 in P.shape
        eng.W0[b['name']]=W.detach().clone();eng.dacc[b['name']]=torch.zeros(b['shape'][0],dtype=W.dtype,device=W.device);eng.P[b['name']]=P
        eng.P0[b['name']]=P.detach().clone();eng.P0norm[b['name']]=P.detach().norm().clone()
        pblocks.append(dict(name=b['name']+'::p',owner=b['name'],parameter=None,tail=False,projected=False,lr1_p=True,shape=(P.numel(),)))
    assert len(pblocks)==6*L
    c.blocks=[b for b in c.blocks if not b['tail']]+pblocks+[b for b in c.blocks if b['tail']];offset=0
    for b in c.blocks:b['start']=offset;offset+=math.prod(b['shape']);b['end']=offset
    c.tail_mask=torch.zeros(offset,dtype=torch.bool,device=c.device)
    for b in c.blocks:
        if b['tail']:c.tail_mask[b['start']:b['end']]=True
    c.active_blocks=[b for b in c.blocks if not b.get('lr1_p')];c.active=[b['parameter'] for b in c.active_blocks]
    pmap=[b for b in c.blocks if b.get('lr1_p')]
    def raw_gradient(record):
        loss=c.loss_fn(net,record);grads=torch.autograd.grad(loss,c.active,allow_unused=False)
        vector=torch.zeros(c.tail_mask.numel(),device=c.device);full={}
        for b,g in zip(c.active_blocks,grads):
            if b['projected']:
                if b['name'] in eng.core:full[b['name']]=g
                g=c.projectors[b['name']].project(g,batch=False)
                if g.shape[0]==1:g=g.t()
            vector[b['start']:b['end']]=g.detach().reshape(-1)
        for b in pmap:
            n=b['owner'];G=full[n];P=eng.P[n];d=eng.dacc[n]
            gp=(d@G) if P.shape[0]==1 else (G@d)
            vector[b['start']:b['end']]=gp.detach().reshape(-1)
        return vector
    c.raw_gradient=raw_gradient
    def rebuild():
        for n in eng.core:
            P=eng.P[n];d=eng.dacc[n];W=actual[n]
            W.data.copy_(eng.W0[n]+(d[:,None]@P if P.shape[0]==1 else P@d[None,:]))
    eng.rebuild=rebuild
    eng.optimizer=LR1Adam(eng,row['learning_rate'],row['tail_learning_rate'],eng.divisor,row.get('bias_lr_multiplier',1.),row.get('p_lr_multiplier',1.))
    eng.mask=c.tail_mask;eng.total_coordinates=eng.mask.numel();eng.tail_size=int(eng.mask.sum());eng.core_coordinates=eng.total_coordinates-eng.tail_size
    if eng.core_coordinates!=expected_core(net.config)+6*L*int(net.config.hidden_size):raise RuntimeError('LR1 inventory')  # base 264,537+55,296; large 618,585+147,456
