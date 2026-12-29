"""G7 S track: the whole protected vector of the lr1 + frozen-vocabulary scheme as one flat vector, and training restricted to
theta = theta_prev + U c (U: n x k fixed, public). Generalises g6_lowbias.py from the biases to every protected coordinate.

Mechanism inside the existing layout (a k-dimensional Gaussian mechanism on c):
  - per-record raw gradient g -> [U^T g, 0, ..., 0] before clipping (joint clip <= C unchanged);
  - noise sigma*C on the k slot coordinates only (the other n - k carry no data and get no noise);
  - after the protected Adam update the slot displacement is dc; every protected value is restored and moved by U (m dc).
Slots are the first k coordinates; they must lie in bias / rank-1 d blocks (multiplier 1), asserted.
"""
import torch


def blocks(eng):
    out = [b for b in eng.carrier.blocks if not b['tail']]
    assert eng.tail_size == 0 and all(a['end'] == b['start'] for a, b in zip(out, out[1:])) and out[0]['start'] == 0 and out[-1]['end'] == eng.mask.numel()
    return out


def views(eng):
    """Live tensors holding each block's protected values, in layout order."""
    v = []
    for b in blocks(eng):
        if b.get('lr1_p'):
            v.append(eng.P[b['owner']])
        elif b['projected']:
            v.append(eng.dacc[b['name']])
        else:
            v.append(b['parameter'])
        assert v[-1].numel() == b['end'] - b['start'], b['name']
    return v


@torch.no_grad()
def flat(eng):
    return torch.cat([t.detach().reshape(-1).double() for t in views(eng)])


@torch.no_grad()
def assign(eng, vec):
    o = 0
    for t in views(eng):
        n = t.numel(); t.copy_(vec[o:o + n].reshape(t.shape).to(t.dtype)); o += n
    assert o == vec.numel(); eng.rebuild()


class Subspace:
    def __init__(self, eng, U, lr_mult):
        n = eng.mask.numel(); self.eng = eng; self.U = U.to(eng.mask.device).float().contiguous(); self.k = U.shape[1]; self.m = float(lr_mult)
        assert self.U.shape[0] == n and self.k < n
        for b in blocks(eng):
            if b['start'] < self.k:
                assert not b.get('lr1_p') and b['parameter'] is not eng.model.lm_head.bias, b['name']
        self.zero = torch.zeros(n, dtype=torch.bool, device=eng.mask.device); self.zero[self.k:] = True

    def transform(self, raw):
        c = raw @ self.U; raw.zero_(); raw[:, :self.k] = c
        return raw

    def before(self, step):
        self.prev = flat(self.eng)

    @torch.no_grad()
    def after(self, step):
        delta = flat(self.eng) - self.prev
        if float(delta[self.k:].abs().max()) != 0.:
            raise RuntimeError('Unused subspace slots moved')
        dc = delta[:self.k] * self.m; assign(self.eng, self.prev + self.U.double() @ dc)
        return dict(subspace_dc_norm=float(dc.norm()))
