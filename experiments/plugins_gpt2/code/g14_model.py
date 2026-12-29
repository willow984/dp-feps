"""G14 methods on GPT-2 small. Every method is a set of trainable tensors `theta` plus a pure per-record loss, so per-record
gradients come from torch.func (vmap over records of grad of the loss); nothing is materialised per record beyond what autograd needs.

GPT-2's 48 block linears are Conv1D (y = x W + b, W: in x out). The low-rank rules below are written in nn.Linear orientation
(W_lin = W^T, m = out, n = in) to match the RoBERTa implementation (rand_projector_dp 'std': m >= n -> right projector over n, else left).
With that rule the projector always sits on the 768-wide side, as on RoBERTa.

  adam   DP-Adam, full fine-tuning: every parameter of the transformer (tied embedding included) is trainable.
  lora   DP-LoRA: rank 8, alpha 16, query and value parts of c_attn in every layer; A ~ U(+-1/sqrt(fan_in)) (kaiming_uniform a=sqrt5), B = 0.
         Every other parameter frozen (embedding frozen).            294,912 coordinates (same as RoBERTa-base).
  grape  DP-GRAPE: every block linear gets a Gaussian projector (std 1/16, rank 16); trainable U with W_lin = W0 + U P (right) or
         W0 + P U (left); U = 0 at every refresh (every 100 steps: W0 <- W0 + delta, new P, Adam state of U reset), which is the
         GRAPE update W <- W - lr * project_back(adam direction). All other parameters (embedding, positions, LayerNorm, biases) full-dim.
  feps   DP-FEPS complete scheme: learnable rank-1 update on every block linear (LoRA-1 initialised from a fixed Gaussian projector,
         p ~ N(0, 1), d = 0; W_lin = W0 + d p^T (right) or W0 + p d^T (left)), all biases, and the vocabulary component
         E = E0 + Q A R^T at both ends computed implicitly: x_v = e_v + (q_v A) R^T, logits = h E0^T + ((h R) A^T) Q^T.
Group labels: 'vocab' = the 32 coefficients A (feps only); everything else 'block'.

Dropout is record-local (RecordDropout, the hash of the RoBERTa rows' full_dropout.py): a record's mask depends only on
(run seed, step, module, record id, coordinate), so adding or removing another record, moving it to another micro-batch or
changing the padded length never changes it. The masks are public and deterministic; they are not part of the DP noise.
"""
import hashlib, math
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F
from transformers.pytorch_utils import Conv1D
from g14_common import load_model, ROOT, EOS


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


class Gpt2DP:
    def __init__(self, method, task, row, label_ids=None):
        self.method, self.task, self.row = method, task, row
        self.core_method = method = method.removesuffix('_feps')
        self.has_tail = self.method == 'feps' or self.method.endswith('_feps')
        self.net = load_model(); tr = self.net.transformer; dev = tr.wte.weight.device
        self.E0 = tr.wte.weight; self.V, self.h = self.E0.shape
        self.labels = None if task == 'PMC' else torch.tensor(label_ids, device=dev)
        self.convs = {n: m for n, m in tr.named_modules() if isinstance(m, Conv1D)}; assert len(self.convs) == 48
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
                    p = torch.randn(n_in if side == 'right' else m_out, generator=g).to(dev)   # std 1/rank = 1
                    self._add(f'D:{n}', torch.zeros(m_out if side == 'right' else n_in, device=dev), 'block')
                    self._add(f'P:{n}', p, 'block', float(row['p_lr_multiplier']))
        if self.has_tail:
            geo = ROOT / row['geometry_dir']
            self.Q = torch.load(geo / 'public_left_q8.pt', weights_only=True).to(dev).float()
            self.R = torch.load(geo / 'public_right_r4.pt', weights_only=True).to(dev).float()
            assert self.Q.shape == (self.V, 8) and self.R.shape == (self.h, 4)
            self._add('H:A', torch.zeros(8, 4, device=dev), 'vocab')
        for n, m in self.convs.items():
            m.forward = self._conv_forward(n, m.forward)
        self.cur = None
        self.dseed, self.dstep, self.dkey = int(row['seed']), 0, None
        mods = dict(self.net.named_modules()); drops = [n for n, m in mods.items() if isinstance(m, nn.Dropout)]; assert len(drops) == 37
        for j, n in enumerate(drops):
            parent, _, leaf = n.rpartition('.'); mods[parent]._modules[leaf] = RecordDropout(mods[n].p, self, j)

    def _add(self, name, value, group, mult=1.):
        self.theta[name] = value; self.group[name] = group; self.mult[name] = mult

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

    def out(self, t, h, rows=None):
        W = t['T:wte.weight'] if 'T:wte.weight' in t else self.E0
        W = W if rows is None else W[rows]
        logits = h @ W.T
        if self.has_tail:
            Q = self.Q if rows is None else self.Q[rows]
            logits = logits + ((h @ self.R) @ t['H:A'].T) @ Q.T
        return logits

    def hidden(self, t, ids):
        return self.hidden_from(t, self.embed(t, ids))

    def hidden_from(self, t, emb):
        self.cur = t
        over = {k[2:]: v for k, v in t.items() if k.startswith('T:')}
        return functional_call(self.net.transformer, over, (), dict(inputs_embeds=emb[None], use_cache=False))[0][0]

    def record_loss_rows(self, t, e_in, e_lab, pos, label, key):
        """Classification with a trainable full-dim embedding (adam, grape): the same loss as record_loss, written as a function of
        the embedding rows it reads (input rows e_in = W[ids], label rows e_lab = W[label_ids]); t holds every other trainable.
        The per-record embedding gradient is then the scatter of d/de_in and d/de_lab onto those rows (g14_dp.Trainer, sparse path)."""
        self.dkey = key
        h = self.hidden_from(t, e_in).index_select(0, pos.reshape(1))
        return F.cross_entropy(h @ e_lab.T, label.reshape(1))

    # ---- per-record objectives (unbatched; vmapped by the caller) ----
    def record_loss(self, t, ids, pos, label, key):
        """PMC: mean next-token CE over the record's own targets, positions 1 .. len-1 (pos = len-1 of them; a shorter record is
        right-padded in the batch and its padding is masked out, as G12 computes it record by record)."""
        self.dkey = key
        if self.task == 'PMC':
            ce = F.cross_entropy(self.out(t, self.hidden(t, ids)[:-1]), ids[1:], reduction='none')
            valid = (torch.arange(ce.shape[0], device=ce.device) < pos).to(ce.dtype)
            return (ce * valid).sum() / valid.sum()
        h = self.hidden(t, ids).index_select(0, pos.reshape(1))
        return F.cross_entropy(self.out(t, h, self.labels), label.reshape(1))

    def record_output(self, t, ids, pos, label):
        """Evaluation: PMC -> (summed CE, correct, tokens) over the record's own targets (padding masked); classification ->
        label-word logits."""
        if self.task == 'PMC':
            lg = self.out(t, self.hidden(t, ids)[:-1]); y = ids[1:]
            valid = (torch.arange(y.shape[0], device=y.device) < pos).to(lg.dtype)
            return torch.stack([(F.cross_entropy(lg, y, reduction='none') * valid).sum(), ((lg.argmax(-1) == y).to(lg.dtype) * valid).sum(), valid.sum()])
        return self.out(t, self.hidden(t, ids).index_select(0, pos.reshape(1)), self.labels)[0]

    # ---- GRAPE refresh ----
    @torch.no_grad()
    def grape_refresh(self, k):
        """Fold the current low-rank delta into W0 and draw projector k; the caller resets the Adam state of every U."""
        for j, (n, m) in enumerate(self.convs.items()):
            U, P = self.theta[f'U:{n}'], self.proj[n]
            delta_lin = U @ P if self.adapt[n] == 'right' else P @ U          # m_out x n_in
            m.weight.add_(delta_lin.T); U.zero_()
            self.proj[n] = self._projector(j, k, self.adapt[n], *m.weight.shape)

    def counts(self):
        return dict(block=sum(v.numel() for k, v in self.theta.items() if self.group[k] == 'block'),
                    vocab=sum(v.numel() for k, v in self.theta.items() if self.group[k] == 'vocab'))


def batch(rows, device):
    """Right-padded ids (pad = EOS; causal attention never lets a real position see a later pad), prediction position, label."""
    L = max(len(r['input_ids']) for r in rows)
    ids = torch.full((len(rows), L), EOS, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r['input_ids'])] = torch.tensor(r['input_ids'])
    pos = torch.tensor([len(r['input_ids']) - 1 for r in rows]); lab = torch.tensor([r.get('label', 0) for r in rows])
    return ids.to(device), pos.to(device), lab.to(device)
