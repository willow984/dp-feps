"""Qwen2.5-0.5B methods adapted from G17's GPT-2 per-record model."""
import hashlib
import math
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F
from g14_common import load_model, SOURCE, EOS

KEYS = {}


def record_keys(rows, device):
    for row in rows:
        rid = row['id']
        if rid not in KEYS:
            value = int.from_bytes(hashlib.sha256(str(rid).encode()).digest()[:8], 'little')
            KEYS[rid] = value if value < 2**63 else value - 2**64
    return torch.tensor([KEYS[row['id']] for row in rows], dtype=torch.int64, device=device)


class QwenDP:
    def __init__(self, method, task, row, label_ids=None):
        self.method, self.task, self.row = method, task, row
        self.core_method = core = 'feps' if method == 'frozen' else method.removesuffix('_feps')
        self.has_tail = method == 'feps' or method.endswith('_feps')
        self.net = load_model()
        self.E0 = self.net.model.embed_tokens.weight
        self.V, self.h = self.E0.shape
        dev = self.E0.device
        self.labels = None if task in ('PMC', 'TGPP') else torch.tensor(label_ids, device=dev)
        self.convs = {name: layer for name, layer in self.net.model.named_modules() if isinstance(layer, nn.Linear)}
        if len(self.convs) != 7 * self.net.config.num_hidden_layers:
            raise ValueError('Qwen block-linear structure differs from the specification')
        self.theta, self.group, self.mult, self.adapt, self.proj = {}, {}, {}, {}, {}
        generator = torch.Generator().manual_seed(int(row['init_seed']))
        for name, parameter in self.net.model.named_parameters():
            word = name == 'embed_tokens.weight'
            train = (core == 'adam' or
                     (core == 'grape' and name.removesuffix('.weight') not in self.convs) or
                     (core == 'feps' and name.endswith('.bias')))
            if train and not (word and self.has_tail):
                key = 'T:wte.weight' if word else 'T:' + name
                self._add(key, parameter.detach().clone(), 'block')
        for j, (name, layer) in enumerate(self.convs.items()):
            ni, no = layer.in_features, layer.out_features
            side = 'right' if no >= ni else 'left'
            self.adapt[name] = side
            if core == 'lora' and name.endswith(('.q_proj', '.v_proj')):
                a = (torch.rand(8, ni, generator=generator) * 2 - 1) / math.sqrt(ni)
                self._add('L:' + name + ':A', a.to(dev), 'block')
                self._add('L:' + name + ':B', torch.zeros(no, 8, device=dev), 'block')
            elif core == 'grape':
                self.proj[name] = self._projector(j, 0, side, ni, no)
                shape = (no, 16) if side == 'right' else (16, ni)
                self._add('U:' + name, torch.zeros(shape, device=dev), 'block')
            elif core == 'feps':
                p = torch.randn(ni if side == 'right' else no, generator=generator).to(dev)
                self._add('D:' + name, torch.zeros(no if side == 'right' else ni, device=dev), 'block')
                self._add('P:' + name, p, 'block', float(row['p_lr_multiplier']))
            layer.forward = self._linear_forward(name, layer.forward)
        if self.has_tail:
            geometry = SOURCE / row['geometry_dir']
            self.Q = torch.load(geometry / 'public_left_q8.pt', weights_only=True).to(dev).float()
            self.R = torch.load(geometry / 'public_right_r4.pt', weights_only=True).to(dev).float()
            if self.Q.shape != (self.V, 8) or self.R.shape != (self.h, 4):
                raise ValueError('Qwen public basis dimensions differ')
            self._add('H:A', torch.zeros(8, 4, device=dev), 'vocab')
        self.cur = None
        self.dstep = 0

    def _add(self, name, value, group, mult=1.):
        self.theta[name] = value
        self.group[name] = group
        self.mult[name] = mult

    def _projector(self, j, k, side, ni, no):
        g = torch.Generator().manual_seed(int(self.row['init_seed']) * 1_000_003 + k * 10_007 + j)
        shape = (16, ni) if side == 'right' else (no, 16)
        return (torch.randn(shape, generator=g) / 16).to(self.E0.device)

    def _linear_forward(self, name, original):
        def forward(x):
            y = original(x)
            t = self.cur
            if self.core_method == 'lora' and name.endswith(('.q_proj', '.v_proj')):
                return y + (x @ t['L:' + name + ':A'].T) @ t['L:' + name + ':B'].T * 2.
            if self.core_method == 'grape':
                u, p = t['U:' + name], self.proj[name]
                return y + ((x @ p.T) @ u.T if self.adapt[name] == 'right' else (x @ u.T) @ p.T)
            if self.core_method == 'feps':
                d, p = t['D:' + name], t['P:' + name]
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
        over = {k[2:]: v for k, v in t.items() if k.startswith('T:') and k != 'T:wte.weight'}
        return functional_call(self.net.model, over, (),
                               dict(inputs_embeds=emb[None], use_cache=False))[0][0]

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
        if self.task in ('PMC', 'TGPP'):
            ce = F.cross_entropy(self.out(t, self.hidden(t, ids)[:-1]), ids[1:], reduction='none')
            valid = (torch.arange(ce.shape[0], device=ce.device) < pos).to(ce.dtype)
            return (ce * valid).sum() / valid.sum()
        h = self.hidden(t, ids).index_select(0, pos.reshape(1))
        return F.cross_entropy(self.out(t, h, self.labels), label.reshape(1))

    def record_output(self, t, ids, pos, label):
        """Evaluation: PMC -> (summed CE, correct, tokens) over the record's own targets (padding masked); classification ->
        label-word logits."""
        if self.task in ('PMC', 'TGPP'):
            lg = self.out(t, self.hidden(t, ids)[:-1]); y = ids[1:]
            valid = (torch.arange(y.shape[0], device=y.device) < pos).to(lg.dtype)
            return torch.stack([(F.cross_entropy(lg, y, reduction='none') * valid).sum(), ((lg.argmax(-1) == y).to(lg.dtype) * valid).sum(), valid.sum()])
        return self.out(t, self.hidden(t, ids).index_select(0, pos.reshape(1)), self.labels)[0]

    # ---- GRAPE refresh ----
    @torch.no_grad()
    def grape_refresh(self, k):
        for j, (name, layer) in enumerate(self.convs.items()):
            u, p = self.theta['U:' + name], self.proj[name]
            layer.weight.add_(u @ p if self.adapt[name] == 'right' else p @ u)
            u.zero_()
            self.proj[name] = self._projector(j, k, self.adapt[name], layer.in_features, layer.out_features)

    def counts(self):
        return dict(block=sum(v.numel() for k, v in self.theta.items() if self.group[k] == 'block'),
                    vocab=sum(v.numel() for k, v in self.theta.items() if self.group[k] == 'vocab'))


def batch(rows, device):
    """Right-padded ids (pad = EOS; causal attention never lets a real position see a later pad), prediction position, label."""
    L = max(len(r['input_ids']) for r in rows)
    ids = torch.full((len(rows), L), EOS, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r['input_ids'])] = torch.tensor(r['input_ids'])
    pos = torch.tensor([len(r['input_ids']) - 1 for r in rows]); lab = torch.tensor([r['label'] if 'label' in r else 0 for r in rows])
    return ids.to(device), pos.to(device), lab.to(device)
