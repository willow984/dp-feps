"""G6 T7 candidate 丙: low-dimensional public-direction biases ("H32 idea applied to the biases"). Public data only.

The encoder linear biases, LayerNorm biases and output-head (dense, layer_norm) biases of the frozen-vocabulary lr1 scheme
(b, n_b = 103,680 coordinates on RoBERTa-base) are reparameterised as  b = b0 + U c,  U (n_b x k) fixed orthonormal, c in R^k.

Directions U (fixed before training, no privacy cost):
  pub : top-k right singular vectors of the 64 x n_b matrix of per-record bias gradients on public_basis at the pretrained point
  rand: orthonormal basis of a public-seeded Gaussian matrix (control: low dimension without public directions)

Mechanism inside the existing coordinate layout (exactly a k-dimensional Gaussian mechanism on c):
  - per-record raw gradient: the bias slots are replaced by [U^T g_b, 0, ..., 0] BEFORE clipping (joint clip <= C unchanged);
  - Gaussian noise sigma*C on the k slots that carry c; the other n_b - k slots carry no data and get no noise;
  - after the protected Adam update, the k slots' displacement is Delta c; biases are restored and moved by U (m Delta c),
    m = public c-learning-rate multiplier (Adam's direction does not depend on the rate, so this equals Adam with rate m * lr on c).
The other n_b - k slots have zero gradient and zero noise, so Adam leaves them unchanged (asserted every step).
"""
import math
import torch

LINEAR = ('attention.self.query.bias', 'attention.self.key.bias', 'attention.self.value.bias', 'attention.output.dense.bias', 'intermediate.dense.bias', 'output.dense.bias')


def bias_blocks(eng):
    """Carrier blocks of the low-dimensional group, in carrier order."""
    out = []
    for b in eng.carrier.blocks:
        n = b['name']
        if b.get('lr1_p') or b['tail'] or b['projected'] or n == 'lm_head.bias':
            continue
        assert n.endswith(LINEAR) or 'LayerNorm' in n or n in ('lm_head.dense.bias', 'lm_head.layer_norm.bias'), n
        out.append(b)
    return out


def index(eng):
    blocks = bias_blocks(eng); dev = eng.mask.device
    idx = torch.cat([torch.arange(b['start'], b['end'], device=dev) for b in blocks]); return blocks, idx


@torch.no_grad()
def flat(blocks):
    return torch.cat([b['parameter'].detach().reshape(-1) for b in blocks])


@torch.no_grad()
def scatter(blocks, vec):
    o = 0
    for b in blocks:
        n = b['parameter'].numel(); b['parameter'].copy_(vec[o:o + n].reshape(b['parameter'].shape)); o += n
    assert o == vec.numel()


def public_directions(fast, rows, kmax=64):
    """Per-record bias gradients on the public_basis records (eval mode, pretrained point) -> right singular vectors."""
    eng = fast.eng; blocks, idx = index(eng); net = fast.net; net.eval(); gs = []
    for i in range(0, len(rows), 16):
        raw, _ = fast.raw(rows[i:i + 16]); gs.append(raw[:, idx].double())
    net.train(); G = torch.cat(gs)                          # (64, n_b)
    _, S, Vh = torch.linalg.svd(G, full_matrices=False)
    return Vh[:kmax].T.float().contiguous(), S.float()       # (n_b, kmax), singular values


def random_directions(n, k, seed, device):
    g = torch.Generator().manual_seed(int(seed)); X = torch.randn(n, k, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(X); return Q.float().to(device).contiguous()


class LowBias:
    def __init__(self, eng, U, lr_mult):
        self.eng = eng; self.blocks, self.idx = index(eng); self.U = U.to(eng.mask.device); self.k = U.shape[1]; self.m = float(lr_mult)
        assert self.U.shape[0] == self.idx.numel() and self.k <= self.idx.numel()
        self.zero = torch.zeros(eng.mask.numel(), dtype=torch.bool, device=eng.mask.device); self.zero[self.idx[self.k:]] = True
        self.slots = self.idx[:self.k]

    def transform(self, raw):
        g = raw[:, self.idx]; c = g @ self.U
        raw[:, self.idx] = 0; raw[:, self.slots] = c
        return raw

    def before(self, step):
        self.prev = flat(self.blocks).clone()

    @torch.no_grad()
    def after(self, step):
        now = flat(self.blocks); delta = now - self.prev
        if float(delta[self.k:].abs().max()) != 0.:
            raise RuntimeError('Unused low-bias slots moved')
        dc = delta[:self.k] * self.m
        scatter(self.blocks, self.prev + self.U @ dc)
        return dict(lowbias_dc_norm=float(dc.norm()))
