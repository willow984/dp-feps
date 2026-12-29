"""A bounded sensitive residual in the existing H32 carrier.

The caller must supply a full canonical record (inputs AND targets), invariant
under the claimed sensitive-field adjacency. This module cannot infer that
semantic contract from tensors. All inputs are per-record vectors, in actual
carrier coordinates AFTER the fixed public tail scaling.
"""
import math
import torch

C=.5
CT=.05
CC=math.sqrt(C*C-CT*CT)


def ball(v,radius):
    if radius<0 or not math.isfinite(radius) or not torch.isfinite(v).all():
        raise ValueError('Finite vector and nonnegative fixed radius required')
    if radius==0: return torch.zeros_like(v)
    # Fixed inward margin; in real arithmetic this remains projection onto a ball.
    r=radius*(1-8*torch.finfo(v.dtype).eps)
    return v*min(1.,r/max(float(v.double().norm()),1e-300))


def product_clip(vector,tail_mask):
    out=torch.empty_like(vector)
    out[~tail_mask]=ball(vector[~tail_mask],CC)
    out[tail_mask]=ball(vector[tail_mask],CT)
    return out


def query(safe,raw,tail_mask,D,route='tail'):
    if safe.shape!=raw.shape or safe.shape!=tail_mask.shape: raise ValueError('Shape mismatch')
    if not 0<=D<=CT: raise ValueError('This prototype fixes 0 <= D <= tail cap .05')
    residual=raw-safe
    if route=='tail':
        residual[~tail_mask]=0
    elif route!='all': raise ValueError(route)
    residual=ball(residual,D)
    return product_clip(safe+residual,tail_mask)


def field_epsilon(D, *, sigma=3.005340576171875,C=.5,q=.25,T=64,delta=1e-5,orders=None):
    """Conservative RDP of a REVEALED inclusion coin, not hidden-Poisson PLD.

    For field replacement the inclusion distribution is identical on neighbors.
    Revealing that Bernoulli coin gives a mixture of identical and Gaussian
    channels. Common-record sampling coins may also be revealed for this proof.
    No sampled add/remove theorem is substituted for replacement adjacency.
    """
    if not (0<=D<=.05 and sigma>0 and C>0 and 0<=q<=1 and T>=0 and 0<delta<1):
        raise ValueError('Invalid accountant settings')
    if D==0 or q==0 or T==0: return dict(epsilon=0.,alpha=None,without_sampling=0.)
    import mpmath as mp
    with mp.workdps(70):
        radius,nu=mp.mpf(str(D)),mp.mpf(str(sigma))*mp.mpf(str(C))
        rho=(2*radius)**2/(2*nu**2)
        order_grid=orders or [1+x/10 for x in range(1,1000)]+list(range(101,2049))
        candidates=[]
        for alpha in order_grid:
            a=mp.mpf(str(alpha));qq=mp.mpf(str(q))
            moment=(1-qq)+qq*mp.exp(a*(a-1)*rho)
            epsilon=(T*mp.log(moment)+mp.log(1/mp.mpf(str(delta))))/(a-1)
            candidates.append((epsilon,alpha))
        bound,alpha=min(candidates)
        total_rho=T*rho
        no_sampling=total_rho+2*mp.sqrt(total_rho*mp.log(1/mp.mpf(str(delta))))
        # Round up the displayed value to 1e-9; underlying theorem is analytic.
        return dict(epsilon=float(mp.ceil(bound*10**9)/10**9),alpha=alpha,
                    without_sampling=float(mp.ceil(no_sampling*10**9)/10**9))
