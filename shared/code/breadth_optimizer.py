"""DP-AdamBC-inspired correction with a PUBLIC variance floor of 0.1*tau^2.

This is a damped adaptation, not a claimed exact reproduction of the paper.
All operations consume only the already privatized query. Applied equally to
F/Ew/H32, including core and tail. Legacy beta/epsilon placement is retained.
"""
import math
import torch
from h32_reference import Adam

class NoiseCorrectedAdam(Adam):
    def __init__(self,carrier,core_lr,tail_lr,divisor,bias_multiplier,noise_std):
        super().__init__(carrier,core_lr,tail_lr,divisor)
        self.bias_multiplier=float(bias_multiplier);self.tau2=(float(noise_std)/divisor)**2
        self.last_floor_fraction={}
    @torch.no_grad()
    def update(self,query,*,tail,divisor=256):
        c=self.carrier
        if query.shape!=c.tail_mask.shape or divisor!=self.divisor:raise ValueError('Query/divisor')
        mask=c.tail_mask if tail else ~c.tail_mask;value=(query[mask]/divisor).float()
        if not value.numel() or not torch.isfinite(value).all():raise RuntimeError('Invalid protected update')
        s=self.state[tail];s['count']+=1;b1,b2=.9**4,.999**4
        s['first'].mul_(b1).add_(value,alpha=1-b1);s['second'].mul_(b2).addcmul_(value,value,value=1-b2)
        bias2=1-b2**s['count'];floor=.1*self.tau2*bias2
        corrected=(s['second']-self.tau2*bias2).clamp_min(floor)
        self.last_floor_fraction[tail]=float((s['second']-self.tau2*bias2<=floor).float().mean())
        step=self.rates[tail]*math.sqrt(bias2)/(1-b1**s['count'])
        direction=s['first']/(corrected.sqrt()+1e-8);cursor=0
        for b in c.blocks:
            if b['tail']!=tail:continue
            length=b['end']-b['start'];d=direction[cursor:cursor+length].reshape(b['shape']);cursor+=length
            if b['projected']:
                d=c.projectors[b['name']].project_back(d)
                if d.shape!=b['parameter'].shape:d=d.t()
            if not b['parameter'].requires_grad:raise RuntimeError('Frozen update')
            factor=self.bias_multiplier if b['parameter'] is c.model.lm_head.bias else 1.
            b['parameter'].add_(d,alpha=-step*factor)
        if cursor!=value.numel():raise RuntimeError('Inventory')
        return dict(optimizer_group_step=s['count'],learning_rate=self.rates[tail],betas=[b1,b2],variance_correction=self.tau2,floor_fraction=self.last_floor_fraction[tail])
