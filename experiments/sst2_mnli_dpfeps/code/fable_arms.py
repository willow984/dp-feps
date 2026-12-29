"""Exploration arms layered on the reference engine (all choices are public and fixed before a run).

row['fable'] = {'arm': ...}:
  ref    reference behaviour of the row (F / H32, fixed core or lr1). Default.
  rw     lr1 engine, but the per-record gradient of the direction P is zeroed BEFORE clipping:
         P receives only the Gaussian noise (a data-independent random walk); d and biases get the whole clip budget.
  rwx    as lr1, but the P part is zeroed AFTER clipping: identical clip factors to lr1, P still pure noise
         (isolates the contribution of the private P signal).
  gain   direction of P fixed at P0; its norm follows the deterministic schedule g(t) = sqrt(1 + (lr * m * 16)^2 t),
         the expected norm growth of lr1 with P multiplier m (row['fable']['gain_multiplier']). Requires p_lr_multiplier = 0.
  fixed  lr1 engine with p_lr_multiplier = 0 and the P gradient zeroed before clipping (must equal the fixed core; test arm).
"""
import math
import torch
from implicit_carrier_adapter import COORDINATES


class Arm:
    def __init__(self, eng, fast, row):
        self.eng, self.fast, self.row = eng, fast, row; self.cfg = dict(row.get('fable') or {}); self.name = self.cfg.get('arm', 'ref')
        if self.name not in ('ref', 'rw', 'rwx', 'gain', 'fixed'):
            raise ValueError(self.name)
        self.pcols = None
        if self.name != 'ref':
            if not fast.lr1:
                raise ValueError('Arm needs the lr1 engine')
            self.pcols = torch.zeros(eng.mask.numel(), dtype=torch.bool, device=eng.mask.device)
            for b in eng.carrier.blocks:
                if b.get('lr1_p'):
                    self.pcols[b['start']:b['end']] = True
            assert int(self.pcols.sum()) == sum(p.numel() for p in eng.P.values())
        if self.name in ('gain', 'fixed') and float(row.get('p_lr_multiplier', 1.)) != 0.:
            raise ValueError('gain/fixed arms need p_lr_multiplier = 0')
        if self.name in ('rw', 'rwx') and float(row.get('p_lr_multiplier', 1.)) <= 0.:
            raise ValueError('rw arms need a positive p_lr_multiplier')
        if self.name == 'gain':
            if row.get('schedule'):
                raise ValueError('gain schedule defined for constant core rate')
            self.rate = float(row['learning_rate']) * float(self.cfg['gain_multiplier']) * 16.
        self.transform = self._zero_p if self.name in ('rw', 'gain', 'fixed') else None
        self.post = self._zero_p if self.name == 'rwx' else None

    def _zero_p(self, value):
        value[:, self.pcols] = 0
        return value

    def describe(self):
        return dict(arm=self.name, **{k: v for k, v in self.cfg.items() if k != 'arm'})

    def before(self, step):
        pass

    def after(self, step):
        if self.name != 'gain':
            return None
        g = math.sqrt(1. + self.rate ** 2 * step); eng = self.eng
        with torch.no_grad():
            for n, P in eng.P.items():
                P.copy_(eng.P0[n] * g)
            eng.rebuild()
        return dict(gain=g)

    def state(self):
        eng = self.eng; net = eng.model
        s = dict(biases={n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad and p.ndim == 1})
        if hasattr(net, COORDINATES):
            s['A'] = getattr(net, COORDINATES).detach().clone()
        if self.fast.lr1:
            s['d'] = {n: v.clone() for n, v in eng.dacc.items()}; s['P'] = {n: v.clone() for n, v in eng.P.items()}
        return s


def build(eng, fast, row):
    return Arm(eng, fast, row)
