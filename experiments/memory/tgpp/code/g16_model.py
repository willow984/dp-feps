"""G16 GPT-2 causal objective and shared record-local dropout from G14."""
import hashlib, math
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F
from transformers.pytorch_utils import Conv1D
from g16_common import ROOT, EOS, model_path


def _signed(v):
    return v if v < 2**63 else v - 2**64


def _shift(z, s):   # logical right shift of int64
    return (z >> s) & ((1 << (64 - s)) - 1)


class RecordDropout(nn.Module):
    """SplitMix64 of (record key + coordinate + offset(seed, step, module)); keep when the top 24 bits >= p * 2^24."""
    def __init__(self, p, owner, index):
        super().__init__()
        self.p, self.owner, self.index = float(p), owner, index

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        o = self.owner
        if x.ndim == 3:
            L, w = x.shape[1:]; coord = torch.arange(L * w, device=x.device).reshape(1, L, w)
        else:
            H, a, b = x.shape[1:]
            coord = (torch.arange(H, device=x.device)[:, None, None] * 128 * 128 + torch.arange(a, device=x.device)[None, :, None] * 128
                     + torch.arange(b, device=x.device)[None, None, :])[None]
        offset = (o.dseed * 1000000007 + o.dstep * 1000003 + self.index * 10007) % 2**63
        z = o.dkey + coord + offset + _signed(0x9E3779B97F4A7C15)
        z = (z ^ _shift(z, 30)) * _signed(0xBF58476D1CE4E5B9)
        z = (z ^ _shift(z, 27)) * _signed(0x94D049BB133111EB)
        z = z ^ _shift(z, 31)
        keep = _shift(z, 40) >= int(self.p * 2**24)
        return x * keep.to(x.dtype) / (1 - self.p)


KEYS = {}


def record_keys(rows, device):
    """Dropout key of each record: the first 8 bytes of sha256(record id) as a signed int64 (as the RoBERTa rows)."""
    for r in rows:
        if r['id'] not in KEYS:
            KEYS[r['id']] = _signed(int.from_bytes(hashlib.sha256(str(r['id']).encode()).digest()[:8], 'little'))
    return torch.tensor([KEYS[r['id']] for r in rows], dtype=torch.int64, device=device)


class TokenModel:
    def record_loss(self, t, record, key):
        self.dkey = key
        logits, targets = self.logits_targets(t, record)
        return F.cross_entropy(logits, targets)

    def record_output(self, t, record):
        logits, targets = self.logits_targets(t, record)
        return F.cross_entropy(logits, targets, reduction='none').sum(), logits.argmax(-1), targets

    def counts(self):
        return {group: sum(v.numel() for k, v in self.theta.items() if self.group[k] == group)
                for group in ('block', 'vocab')}

    def _add(self, name, value, group, mult=1.):
        self.theta[name] = value; self.group[name] = group; self.mult[name] = mult

    def _geometry(self, row):
        geo = ROOT / row['geometry_dir']
        self.Q = torch.load(geo / 'public_left_q8.pt', weights_only=True).to(self.E0.device).float()
        self.R = torch.load(geo / 'public_right_r4.pt', weights_only=True).to(self.E0.device).float()
        if self.Q.shape != (self.V, 8) or self.R.shape != (self.h, 4):
            raise ValueError('Invalid embedding basis dimensions')
        self._add('H:A', torch.zeros(8, 4, device=self.E0.device), 'vocab')

    def _dropout(self, row):
        self.cur = None
        self.dseed, self.dstep, self.dkey = int(row['seed']), 0, None
        modules = dict(self.net.named_modules())
        names = [name for name, mod in modules.items() if isinstance(mod, nn.Dropout)]
        for i, name in enumerate(names):
            parent, _, leaf = name.rpartition('.')
            modules[parent]._modules[leaf] = RecordDropout(modules[name].p, self, i)


class Gpt2DP(TokenModel):
    def __init__(self, method, row):
        from transformers import GPT2LMHeadModel
        self.method, self.row = method, row
        self.core_method = method = 'feps' if method == 'frozen' else method.removesuffix('_feps')
        self.has_tail = self.method == 'feps' or self.method.endswith('_feps')
        self.net = GPT2LMHeadModel.from_pretrained(model_path('gpt2'), local_files_only=True,
                                                  torch_dtype=torch.float32, attn_implementation='eager').cuda()
        self.net.requires_grad_(False)
        tr = self.net.transformer; dev = tr.wte.weight.device
        if self.net.lm_head.weight is not tr.wte.weight:
            raise ValueError('GPT-2 embeddings must be tied')
        self.E0 = tr.wte.weight; self.V, self.h = self.E0.shape
        self.convs = {n: m for n, m in tr.named_modules() if isinstance(m, Conv1D)}
        self.theta, self.group, self.mult, self.adapt, self.proj = {}, {}, {}, {}, {}
        g = torch.Generator().manual_seed(int(row['init_seed']))   # public initialisation stream (not used for sampling or noise)
        names = dict(tr.named_parameters())
        if method == 'adam':
            full = list(names)
        elif method == 'grape':
            full = [n for n in names if not (n.endswith('.weight') and n[:-7] in self.convs)]
        elif method == 'feps':
            full = [n for n in names if n.endswith('.bias')]
        else:
            full = []
        for n in full:
            if self.has_tail and n == 'wte.weight':
                continue
            self._add('T:' + n, names[n].detach().clone(), 'block')
        if method == 'lora':
            r, bound = 8, 1 / math.sqrt(self.h)
            for i in range(len(tr.h)):
                for part in ('q', 'v'):
                    self._add(f'L:{i}:{part}:A', (torch.rand(r, self.h, generator=g) * 2 - 1).mul(bound).t().contiguous().to(dev), 'block')
                    self._add(f'L:{i}:{part}:B', torch.zeros(r, self.h, device=dev), 'block')
        elif method in ('grape', 'feps'):
            rank = 16 if method == 'grape' else 1
            for j, (n, m) in enumerate(self.convs.items()):
                n_in, m_out = m.weight.shape; side = 'right' if m_out >= n_in else 'left'
                self.adapt[n] = side
                if method == 'grape':
                    self.proj[n] = self._projector(j, 0, side, n_in, m_out)
                    self._add(f'U:{n}', torch.zeros((m_out, rank) if side == 'right' else (rank, n_in), device=dev), 'block')
                else:
                    p = torch.randn(n_in if side == 'right' else m_out, generator=g).to(dev)   # std 1/rank = 1 (G14)
                    if 'p_init_divisor' in row:   # 2026-12-06 diagnostic: RoBERTa reference scale (fixed reference rank 16)
                        p = p / row['p_init_divisor']
                    self._add(f'D:{n}', torch.zeros(m_out if side == 'right' else n_in, device=dev), 'block')
                    self._add(f'P:{n}', p, 'block', float(row['p_lr_multiplier']))
        if self.has_tail:
            self._geometry(row)
        for n, m in self.convs.items():
            m.forward = self._conv_forward(n, m.forward)
        self._dropout(row)

    def _projector(self, j, k, side, n_in, m_out):
        """GRAPE projector for conv j at refresh k: Gaussian, std 1/16, seeded from the public projector seed."""
        g = torch.Generator().manual_seed(int(self.row['init_seed']) * 1_000_003 + k * 10_007 + j)
        shape = (16, n_in) if side == 'right' else (m_out, 16)
        return (torch.randn(shape, generator=g) / 16).to(self.E0.device)

    def _conv_forward(self, name, original):
        def forward(x):
            y = original(x); t = self.cur
            if self.core_method == 'lora' and name.endswith('attn.c_attn'):
                i = int(name.split('.')[1]); s = 16 / 8
                dq = (x @ t[f'L:{i}:q:A']) @ t[f'L:{i}:q:B'] * s; dv = (x @ t[f'L:{i}:v:A']) @ t[f'L:{i}:v:B'] * s
                return y + torch.cat([dq, torch.zeros_like(dq), dv], -1)
            if self.core_method == 'grape':
                U, P = t[f'U:{name}'], self.proj[name]
                return y + ((x @ P.T) @ U.T if self.adapt[name] == 'right' else (x @ U.T) @ P.T)
            if self.core_method == 'feps':
                d, p = t[f'D:{name}'], t[f'P:{name}']
                return y + ((x @ p)[..., None] * d if self.adapt[name] == 'right' else (x @ d)[..., None] * p)
            return y
        return forward

    # ---- embedding at both ends ----
    def embed(self, t, ids):
        if 'T:wte.weight' in t:
            return t['T:wte.weight'][ids]
        e = self.E0[ids]
        return e + (self.Q[ids] @ t['H:A']) @ self.R.T if self.has_tail else e

    def out(self, t, h):
        W = t['T:wte.weight'] if 'T:wte.weight' in t else self.E0
        logits = h @ W.T
        if self.has_tail:
            logits = logits + ((h @ self.R) @ t['H:A'].T) @ self.Q.T
        return logits

    def hidden(self, t, ids):
        self.cur = t
        over = {k[2:]: v for k, v in t.items() if k.startswith('T:')}
        return functional_call(self.net.transformer, over, (),
                               dict(inputs_embeds=self.embed(t, ids)[None], use_cache=False))[0][0]

    def logits_targets(self, t, record):
        ids, length = record
        targets = torch.where(torch.arange(ids.shape[0] - 1, device=ids.device) < length, ids[1:], -100)
        return self.out(t, self.hidden(t, ids)[:-1]), targets

    @staticmethod
    def batch(rows, device):
        width = max(len(r['input_ids']) for r in rows)
        ids = torch.full((len(rows), width), EOS, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row['input_ids'])] = torch.tensor(row['input_ids'])
        return ids.to(device), torch.tensor([len(r['input_ids']) - 1 for r in rows], device=device)

    # ---- GRAPE refresh ----
    @torch.no_grad()
    def grape_refresh(self, k):
        """Fold the current low-rank delta into W0 and draw projector k; the caller resets the Adam state of every U."""
        for j, (n, m) in enumerate(self.convs.items()):
            U, P = self.theta[f'U:{n}'], self.proj[n]
            delta_lin = U @ P if self.adapt[n] == 'right' else P @ U          # m_out x n_in
            m.weight.add_(delta_lin.T); U.zero_()
            self.proj[n] = self._projector(j, k, self.adapt[n], *m.weight.shape)

