"""Longer common first-moment memory: beta1=.9, beta2=.999**4.

Every protected group uses the same change, including F/Ew/H32 core and tail.
DP query is unchanged. This tests temporal smoothing without a learning-rate grid.
"""
import math
import torch
from h32_reference import Adam

class LongerMomentumAdam(Adam):
    def __init__(self,carrier,core_lr,tail_lr,divisor,bias_multiplier):
        super().__init__(carrier,core_lr,tail_lr,divisor);self.bias_multiplier=float(bias_multiplier)
    @torch.no_grad()
    def update(self,query,*,tail,divisor=256):
        c=self.carrier
        if query.shape!=c.tail_mask.shape or divisor!=self.divisor:raise ValueError('Query/divisor')
        value=(query[c.tail_mask if tail else ~c.tail_mask]/divisor).float()
        if not value.numel() or not torch.isfinite(value).all():raise RuntimeError('Invalid protected query')
        s=self.state[tail];s['count']+=1;b1,b2=.9,.999**4
        s['first'].mul_(b1).add_(value,alpha=1-b1);s['second'].mul_(b2).addcmul_(value,value,value=1-b2)
        step=self.rates[tail]*math.sqrt(1-b2**s['count'])/(1-b1**s['count']);direction=s['first']/(s['second'].sqrt()+1e-8);cursor=0
        for b in c.blocks:
            if b['tail']!=tail:continue
            n=b['end']-b['start'];d=direction[cursor:cursor+n].reshape(b['shape']);cursor+=n
            if b['projected']:
                d=c.projectors[b['name']].project_back(d)
                if d.shape!=b['parameter'].shape:d=d.t()
            if not b['parameter'].requires_grad:raise RuntimeError('Frozen update')
            rate=step*(self.bias_multiplier if b['parameter'] is c.model.lm_head.bias else 1.)
            b['parameter'].add_(d,alpha=-rate)
        if cursor!=value.numel():raise RuntimeError('Optimizer inventory')
        return dict(optimizer_group_step=s['count'],learning_rate=self.rates[tail],betas=[b1,b2])
