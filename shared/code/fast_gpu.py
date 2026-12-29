"""Batched per-record gradients for the goal engine (F / H32 / lr1), device-agnostic (G6 T4 port of the CPU exploration fast.py).

The reference engine (ref/code) calls autograd once per record and projects full weight gradients.
Here one batched forward/backward gives delta = d(sum of record losses)/d(module output) for every module
that owns a protected block; the per-record gradient of each block follows in closed form:

  bias b (Linear / LayerNorm):     sum_t delta_t
  rank-1 right  W = W0 + d P:      d-grad = sum_t delta_t (P x_t)        lr1 P-grad = sum_t (d . delta_t) x_t
  rank-1 left   W = W0 + P d^T:    d-grad = sum_t (P . delta_t) x_t      lr1 P-grad = sum_t delta_t (d . x_t)
  vocabulary A  E = E0 + Q A R^T:  Q[ids]^T (delta_emb R)  +  (delta_logits Q)^T (z R)      (both tied paths, merged)
  output bias:                     sum over predicted positions of delta_logits
Nothing else is changed: clipping math, noise, Adam and the lr1 rebuild are the reference engine's own code
(eng.begin_step / eng.finish_step). Padding beyond the longest record of a chunk is trimmed and records are
bucketed by length (the attention mask makes both exact).
"""
import json, os
import torch
from torch.nn import functional as F
from transformers.activations import gelu
from implicit_carrier_adapter import COORDINATES, LEFT, RIGHT
from dual_privacy import CC, CT

VB = 'lm_head.bias'
MLM = ('PM', 'WT')


def buckets(recs, budget=2600, cap=64):
    """Length-sorted chunks with at most `budget` padded tokens (and `cap` records) each."""
    order = sorted(range(len(recs)), key=lambda i: sum(recs[i]['attention_mask'])); out, cur = [], []
    for i in order:
        L = sum(recs[i]['attention_mask'])
        if cur and ((len(cur) + 1) * L > budget or len(cur) >= cap):
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


class Fast:
    def __init__(self, eng, task):
        self.eng, self.c, self.net, self.task = eng, eng.carrier, eng.model, task
        self.tape = None; self.lr1 = hasattr(eng, 'P'); self.h32 = eng.arm == 'H32'
        if eng.arm not in ('F', 'H32'):
            raise ValueError('Fast path covers F and H32 only')
        mods = dict(self.net.named_modules()); self.owners = {}
        for b in self.c.blocks:
            n = b['name']
            if b.get('lr1_p') or b['tail'] or n == VB:
                continue
            mod, _, kind = n.rpartition('.'); assert kind in ('weight', 'bias'), n
            assert (kind == 'weight') == bool(b['projected']), n
            self.owners.setdefault(mod, {})[kind] = n
        for mod in self.owners:
            mods[mod].register_forward_hook(self._capture(mod))
        if self.h32:
            self.net.roberta.embeddings.word_embeddings.register_forward_hook(self._capture('::embedding'))
        self.dev = next(self.net.parameters()).device
        self.block = {b['name']: b for b in self.c.blocks}
        self.tail_name = [b['name'] for b in self.c.blocks if b['tail']]
        assert len(self.tail_name) == (1 if self.h32 else 0)

    def _capture(self, key):
        def hook(module, inp, out):
            if self.tape is not None:
                assert out.requires_grad, key
                self.tape[key] = (inp[0], out)
            return None
        return hook

    # ---- batched forward -----------------------------------------------------------------------
    def forward(self, recs):
        """Returns per-record loss, the prediction logits (label logits or full-vocabulary rows) and head features."""
        net = self.net; B = len(recs); dev = self.dev
        ids = torch.tensor([r['input_ids'] for r in recs], device=dev); am = torch.tensor([r['attention_mask'] for r in recs], device=dev)
        L = int(am.sum(1).max()); assert bool((am[:, :L].sum(1) == am.sum(1)).all())
        hidden = net.roberta(input_ids=ids[:, :L], attention_mask=am[:, :L])[0]
        cls = self.task not in MLM
        pos = torch.tensor([[r['mask_position']] for r in recs] if cls else [r['masked_positions'] for r in recs], device=dev)
        z = hidden[torch.arange(B, device=dev)[:, None], pos]
        x = net.lm_head.layer_norm(gelu(net.lm_head.dense(z)))
        E0 = net.roberta.embeddings.word_embeddings.weight; bias = net.lm_head.bias; xr = None
        if self.h32:
            A = getattr(net, COORDINATES); Q, R = getattr(net, LEFT), getattr(net, RIGHT); xr = x @ R
        if cls:
            vids = torch.tensor(recs[0]['verbalizer_ids'], device=dev); assert all(r['verbalizer_ids'] == recs[0]['verbalizer_ids'] for r in recs)
            logits = x[:, 0] @ E0[vids].T + bias[vids]
            if self.h32:
                logits = logits + (xr[:, 0] @ A.T) @ Q[vids].T
            loss = F.cross_entropy(logits, torch.tensor([r['label'] for r in recs], device=dev), reduction='none'); extra = None
        else:
            logits = x @ E0.T + bias
            if self.h32:
                logits = logits + (xr @ A.T) @ Q.T
            targets = torch.tensor([r['targets'] for r in recs], device=dev)
            token = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction='none').view(B, -1)
            loss = token.mean(1); extra = (targets, token)
        return loss, logits, xr, ids[:, :L], extra

    # ---- per-record raw gradients, same coordinate layout as carrier.raw_gradient ----------------
    def raw(self, recs):
        B = len(recs); cls = self.task not in MLM; eng = self.eng; self.tape = {}
        try:
            loss, logits, xr, ids, _ = self.forward(recs); tape = self.tape
        finally:
            self.tape = None
        keys = list(tape); deltas = torch.autograd.grad(loss.sum(), [tape[k][1] for k in keys] + [logits])
        dl = deltas[-1]; delta = dict(zip(keys, deltas[:-1]))
        raw = torch.zeros(B, self.c.tail_mask.numel(), device=self.dev)
        with torch.no_grad():
            for mod, kinds in self.owners.items():
                x, _ = tape[mod]; g = delta[mod]
                if 'bias' in kinds:
                    b = self.block[kinds['bias']]; raw[:, b['start']:b['end']] = g.sum(1)
                wname = kinds.get('weight')
                if wname:
                    b = self.block[wname]; P = self.c.projectors[wname].proj_matrix
                    if P.shape[0] == 1:   # right
                        raw[:, b['start']:b['end']] = torch.einsum('btm,bt->bm', g, (x @ P.t()).squeeze(-1))
                        if self.lr1:
                            pb = self.block[wname + '::p']; raw[:, pb['start']:pb['end']] = torch.einsum('bt,btn->bn', g @ eng.dacc[wname], x)
                    else:                 # left
                        raw[:, b['start']:b['end']] = torch.einsum('bt,btn->bn', (g @ P).squeeze(-1), x)
                        if self.lr1:
                            pb = self.block[wname + '::p']; raw[:, pb['start']:pb['end']] = torch.einsum('btm,bt->bm', g, x @ eng.dacc[wname])
            b = self.block[VB]
            if cls:
                vids = torch.tensor(recs[0]['verbalizer_ids'], device=self.dev); raw[:, b['start'] + vids] = dl
            else:
                raw[:, b['start']:b['end']] = dl.sum(1)
            if self.h32:
                Q, R = getattr(self.net, LEFT), getattr(self.net, RIGHT); tb = self.block[self.tail_name[0]]
                keep = ids.ne(self.net.roberta.embeddings.word_embeddings.padding_idx).unsqueeze(-1)   # reference detaches the padding rows
                gin = torch.einsum('btk,btr->bkr', F.embedding(ids, Q) * keep, delta['::embedding'] @ R)
                gout = torch.einsum('bk,br->bkr', dl @ Q[vids], xr[:, 0]) if cls else torch.einsum('bpk,bpr->bkr', dl @ Q, xr)
                raw[:, tb['start']:tb['end']] = (gin + gout).reshape(B, -1)
        return raw, loss.detach()

    def clip(self, raw):
        """Vectorised copy of legacy clipped_query (double precision, fixed inward margin)."""
        # margin: the reference uses 1 - 8 eps with an accurate 1-D norm; the batched row norm is less accurate (one record in
        # ~45k hit the final check on 2026-11-10), so the inward margin here is 1e-12 (relative change of the query: 1e-12).
        eng = self.eng; mask = eng.mask; C = eng.C; value = raw.double(); margin = 1 - 1e-12
        if not torch.isfinite(value).all():
            raise RuntimeError('Nonfinite record gradient')
        core = value[:, ~mask]; cap = C if eng.arm == 'F' else CC * (C / .5)
        cn = core.norm(dim=1); value[:, ~mask] = core * torch.clamp(cap * margin / cn.clamp_min(1e-300), max=1.)[:, None]
        tn = torch.zeros_like(cn)
        if bool(mask.any()):
            tail = value[:, mask] * self.c.tail_scale; tcap = CT * (C / .5)
            tn = tail.norm(dim=1); value[:, mask] = tail * torch.clamp(tcap * margin / tn.clamp_min(1e-300), max=1.)[:, None]
        if float(value.norm(dim=1).max()) > C:
            raise RuntimeError('Per-record norm exceeds the privacy contract')
        return value, cn, tn

    def step(self, recs, streams, seed, transform=None, post=None):
        """One protected update with the reference begin_step / finish_step.
        `transform(raw)` edits the per-record raw gradients before clipping, `post(q)` the clipped ones (ablation arms only;
        both may only zero coordinates, so the per-record norm bound <= C is preserved)."""
        eng = self.eng; self.net.train(); eng.begin_step(); stats = dict(core_norms=[], tail_norms=[], loss=[], records=len(recs))
        budget = int(os.environ.get('FABLE_BUDGET', 4096 if self.task in MLM else 2600))
        for j, idx in enumerate(buckets(recs, budget=budget)):
            torch.manual_seed(int(seed) + j)
            raw, loss = self.raw([recs[i] for i in idx])
            if transform is not None:
                raw = transform(raw)
            q, cn, tn = self.clip(raw)
            if post is not None:
                q = post(q)
            eng.sums.add_(q.sum(0))
            stats['core_norms'] += cn.tolist(); stats['tail_norms'] += tn.tolist(); stats['loss'] += loss.tolist()
        return eng.finish_step(streams), stats

    # ---- evaluation ----------------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, rows, path=None):
        net = self.net; training = net.training; net.eval(); assert self.tape is None; out = [None] * len(rows)
        try:
            for idx in buckets(rows, budget=1300 if self.task in MLM else 6000, cap=128):
                recs = [rows[i] for i in idx]; loss, logits, _, _, extra = self.forward(recs)
                if self.task in MLM:
                    targets, token = extra; pred = logits.argmax(-1)
                    for j, i in enumerate(idx):
                        out[i] = dict(id=rows[i].get('id'), targets=targets[j].tolist(), predictions=pred[j].tolist(), token_losses=token[j].double().tolist())
                else:
                    prob = logits.softmax(-1).double()
                    for j, i in enumerate(idx):
                        out[i] = dict(id=rows[i]['id'], label=rows[i]['label'], label_logits=logits[j].double().tolist(), probabilities=prob[j].tolist(),
                                      prediction=int(logits[j].argmax()), loss=float(loss[j]))
        finally:
            net.train(training)
        if path is not None:
            with open(path, 'x') as f:
                for o in out:
                    f.write(json.dumps(o) + '\n')
        if self.task in MLM:
            tok = sum(len(o['targets']) for o in out); correct = sum(int(a == b) for o in out for a, b in zip(o['targets'], o['predictions']))
            return dict(loss=sum(sum(o['token_losses']) for o in out) / tok, accuracy=correct / tok, records=len(out), masked_tokens=tok)
        return dict(loss=sum(o['loss'] for o in out) / len(out), accuracy=sum(o['prediction'] == o['label'] for o in out) / len(out), records=len(out))
