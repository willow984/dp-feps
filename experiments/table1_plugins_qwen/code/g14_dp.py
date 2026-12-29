"""G19 DP step adapted from G17's G14 trainer: Poisson sampling -> per-record gradients -> clipping ->
sum -> Gaussian noise sigma*C on every trainable coordinate -> divide by the expected batch size -> Adam (project constants).

Clipping
  adam / lora / grape: one ball, ||g_i|| <= C over all trainable coordinates.
  feps: two groups (method section 3.2.3): block group (rank-1 d, p and biases) <= C*sqrt(0.99); vocabulary group: the 32 coefficient
        gradients are multiplied by the public scale s, then <= 0.1*C. The squared caps add up to C^2, so one Gaussian of std sigma*C on
        every coordinate (scaled space for the vocabulary group) gives the same guarantee as one ball of radius C.
One Gaussian event per logical step (also for an empty batch). Sampling and noise use torchcsprng's /dev/urandom generator.
Every clipped contribution is formed and summed in float64 from the exact vector whose norm was checked (sparse path: rows merged
first), so the asserted bound is the bound of what is added. Qwen uses no dropout, so no random op runs
inside vmap (default randomness='error').
"""
import math
import torch
import torchcsprng
from torch.func import vmap, grad_and_value
from g14_common import BETAS
from g14_model import batch, record_keys

SHRINK = 1 - 1e-6   # inward rounding margin of the clipping factor (float32 norms)


class Trainer:
    def __init__(self, model, row, *, accumulation_dtype=torch.float64):
        self.m, self.row = model, row
        self.accumulation_dtype = accumulation_dtype
        self.C, self.sigma, self.divisor = float(row['C']), float(row['sigma']), float(row['q']) * int(row['N'])
        self.lr = {k: (row['tail_learning_rate'] if model.group[k] == 'vocab' else row['learning_rate']) * model.mult[k] for k in model.theta}
        self.state = {k: dict(m=torch.zeros_like(v), v=torch.zeros_like(v), count=0) for k, v in model.theta.items()}
        self.scale = float(row['tail_scale']) if model.has_tail else None
        self.caps = dict(block=self.C * math.sqrt(.99), vocab=.1 * self.C) if model.has_tail else dict(block=self.C)
        assert abs(sum(c * c for c in self.caps.values()) - self.C ** 2) < 1e-12 * self.C ** 2   # privacy: total sensitivity C
        self.gen = torchcsprng.create_random_device_generator('/dev/urandom')
        self.mb = int(row['microbatch']); self.steps_done = 0
        self.per_record = vmap(grad_and_value(model.record_loss), in_dims=(None, 0, 0, 0, 0))
        # Sparse path (classification with a trainable full-dim embedding): differentiate w.r.t. the rows the record reads.
        self.sparse = model.task in ('SST2', 'MNLI') and 'T:wte.weight' in model.theta
        self.per_record_rows = vmap(grad_and_value(model.record_loss_rows, argnums=(0, 1, 2)), in_dims=(None, 0, 0, 0, 0, 0))

    def grads(self, ids, pos, lab, key):
        """Per-record gradients {name: (b, ...)} and losses. Sparse path: 'T:wte.weight' is returned as (rows, merged, sq) with
        rows (b, n) the embedding rows read by each record (input ids, then label ids), merged (b, n, h) float64 the dense per-record
        gradient of each distinct row, held at its first position (later repeats of the row hold 0), and sq (b,) its squared norm."""
        t = self.m.theta
        if not self.sparse:
            return self.per_record(t, ids, pos, lab, key)
        W = t['T:wte.weight']; rest = {k: v for k, v in t.items() if k != 'T:wte.weight'}; b = ids.shape[0]
        e_lab = W[self.m.labels].expand(b, -1, -1)
        (g, g_in, g_lab), loss = self.per_record_rows(rest, W[ids], e_lab, pos, lab, key)
        rows = torch.cat([ids, self.m.labels.expand(b, -1)], 1); vals = torch.cat([g_in, g_lab], 1).double(); n = rows.shape[1]
        same = rows[:, :, None] == rows[:, None, :]
        first = ~(same & torch.ones(n, n, dtype=torch.bool, device=rows.device).tril(-1)).any(2)   # no earlier position reads the row
        merged = torch.bmm(same.double(), vals) * first[..., None]
        g['T:wte.weight'] = (rows, merged, merged.pow(2).flatten(1).sum(1))
        return g, loss

    def sample(self, N):
        return torch.where(torch.rand(N, generator=self.gen) < float(self.row['q']))[0].tolist()

    def clipped_sum(self, rows):
        m = self.m; t = m.theta; dev = m.E0.device
        sums = {k: torch.zeros(v.shape, dtype=self.accumulation_dtype, device=dev) for k, v in t.items()}
        stats = dict(loss=[], norm_block=[], norm_vocab=[])
        for i in range(0, len(rows), self.mb):
            ids, pos, lab = batch(rows[i:i + self.mb], dev)
            g, loss = self.grads(ids, pos, lab, record_keys(rows[i:i + self.mb], dev))
            sq = {grp: torch.zeros(ids.shape[0], dtype=torch.float64, device=dev) for grp in self.caps}
            for k, x in g.items():
                s2 = x[2] if isinstance(x, tuple) else x.flatten(1).double().pow(2).sum(1)
                sq[m.group[k]] += s2 * (self.scale ** 2 if m.group[k] == 'vocab' else 1.)
            factor = {}
            for grp, cap in self.caps.items():
                norm = sq[grp].sqrt(); factor[grp] = cap / torch.clamp(norm, min=cap) * SHRINK
                assert bool((factor[grp] * norm <= cap).all())   # privacy: per-record group norm <= cap
                stats['norm_' + grp] += norm.tolist()
            for k, x in g.items():
                f = factor[m.group[k]] * (self.scale if m.group[k] == 'vocab' else 1.)   # float64
                if isinstance(x, tuple):   # sparse embedding gradient: add the clipped merged rows in place
                    emb_rows, merged, _ = x
                    sums[k].index_add_(0, emb_rows.flatten(), (merged * f[:, None, None]).flatten(0, 1))
                else:
                    sums[k] += torch.einsum('b,b...->...', f, x.double())
            stats['loss'] += loss.tolist()
            del x, g
        return sums, stats

    @torch.no_grad()
    def step(self, rows):
        m = self.m; m.dstep = self.steps_done
        if m.core_method == 'grape' and self.steps_done > 0 and self.steps_done % 100 == 0:
            m.grape_refresh(self.steps_done // 100)
            for k in m.theta:
                if k.startswith('U:'):
                    self.state[k] = dict(m=torch.zeros_like(m.theta[k]), v=torch.zeros_like(m.theta[k]), count=0)
        m.net.train()
        with torch.enable_grad():
            sums, stats = self.clipped_sum(rows)
        std = self.sigma * self.C
        for k, s in sums.items():
            s += torch.empty(s.shape, device=s.device, dtype=torch.float32).normal_(0., std, generator=self.gen).double()
        b1, b2 = BETAS
        for k, s in sums.items():
            st = self.state[k]; value = (s / self.divisor).float()
            if not bool(torch.isfinite(value).all()):
                raise FloatingPointError('Non-finite optimizer input')
            st['count'] += 1; st['m'].mul_(b1).add_(value, alpha=1 - b1); st['v'].mul_(b2).addcmul_(value, value, value=1 - b2)
            size = self.lr[k] * math.sqrt(1 - b2 ** st['count']) / (1 - b1 ** st['count'])
            m.theta[k].sub_(st['m'] / (st['v'].sqrt() + 1e-8), alpha=size)
        self.steps_done += 1
        return dict(records=len(rows), mean_loss=sum(stats['loss']) / max(len(rows), 1),
                    clipped_share_block=sum(x >= self.caps['block'] for x in stats['norm_block']) / max(len(rows), 1),
                    clipped_share_vocab=(sum(x >= self.caps['vocab'] for x in stats['norm_vocab']) / max(len(rows), 1)) if 'vocab' in self.caps else None,
                    gaussian_events=1, noise_std=std)


@torch.no_grad()
def evaluate(model, rows, eb, path=None):
    """Classification: argmax over the label words; PMC: token accuracy over each record's own targets and document-mean loss."""
    import json
    model.net.eval(); dev = model.E0.device; out = []
    fn = vmap(model.record_output, in_dims=(None, 0, 0, 0))
    for i in range(0, len(rows), eb):
        ids, pos, lab = batch(rows[i:i + eb], dev); out.append(fn(model.theta, ids, pos, lab).double().cpu())
    out = torch.cat(out); handle = None if path is None else open(path, 'x')
    if model.task in ('PMC', 'TGPP'):
        loss, correct, tokens = out[:, 0], out[:, 1], out[:, 2]
        res = dict(document_mean_loss=float((loss / tokens).mean()), token_accuracy=float(correct.sum() / tokens.sum()), documents=len(rows), target_tokens=int(tokens.sum()))
        rec = [dict(id=r['id'], loss=float(a / c), correct=int(b), tokens=int(c)) for r, a, b, c in zip(rows, loss, correct, tokens)]
    else:
        lab = torch.tensor([r['label'] for r in rows]); ce = torch.nn.functional.cross_entropy(out, lab, reduction='none'); pred = out.argmax(1)
        res = dict(accuracy=float((pred == lab).double().mean()), loss=float(ce.mean()), records=len(rows))
        rec = [dict(id=r['id'], label=r['label'], logits=o.tolist(), prediction=int(p), loss=float(c)) for r, o, p, c in zip(rows, out, pred, ce)]
    if handle:
        for x in rec:
            handle.write(json.dumps(x) + '\n')
        handle.close()
    model.net.train()
    return res
