"""G14 DP trainer for the two dense full-vocabulary TGPP objectives."""
import math
import torch
import torchcsprng
from torch.func import vmap, grad_and_value
from g16_common import BETAS
from g16_model import record_keys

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
        self.per_record = vmap(grad_and_value(model.record_loss), in_dims=(None, 0, 0))

    def sample(self, N):
        return torch.where(torch.rand(N, generator=self.gen) < float(self.row['q']))[0].tolist()

    def clipped_sum(self, rows):
        m = self.m; t = m.theta; dev = m.E0.device
        sums = {k: torch.zeros(v.shape, dtype=self.accumulation_dtype, device=dev) for k, v in t.items()}
        stats = dict(loss=[], norm_block=[], norm_vocab=[])
        for i in range(0, len(rows), self.mb):
            micro = rows[i:i + self.mb]
            g, loss = self.per_record(t, m.batch(micro, dev), record_keys(micro, dev))
            sq = {grp: torch.zeros(len(micro), dtype=torch.float64, device=dev) for grp in self.caps}
            for k, x in g.items():
                s2 = x.flatten(1).double().square_().sum(1)
                sq[m.group[k]] += s2 * (self.scale ** 2 if m.group[k] == 'vocab' else 1.)
            factor = {}
            for grp, cap in self.caps.items():
                norm = sq[grp].sqrt(); factor[grp] = cap / torch.clamp(norm, min=cap) * SHRINK
                assert bool((factor[grp] * norm <= cap).all())   # privacy: per-record group norm <= cap
                stats['norm_' + grp] += norm.tolist()
            for k, x in g.items():
                f = factor[m.group[k]] * (self.scale if m.group[k] == 'vocab' else 1.)   # float64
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
    """Compute full-vocabulary accuracy and save predictions and targets by record."""
    import json
    model.net.eval()
    fn = vmap(model.record_output, in_dims=(None, 0))
    records = []
    for i in range(0, len(rows), eb):
        batch = rows[i:i + eb]
        losses, preds, targets = fn(model.theta, model.batch(batch, model.E0.device))
        for r, loss, prediction, target in zip(batch, losses.tolist(), preds.tolist(), targets.tolist()):
            pairs = [(p, y) for p, y in zip(prediction, target) if y != -100]
            p, y = zip(*pairs)
            records.append(dict(id=r['id'], loss=loss / len(y), prediction=p, targets=y))
    correct = sum(sum(p == y for p, y in zip(r['prediction'], r['targets'])) for r in records)
    tokens = sum(len(r['targets']) for r in records)
    if path is not None:
        with path.open('x') as stream:
            for r in records:
                stream.write(json.dumps(r, allow_nan=False) + '\n')
    model.net.train()
    return dict(document_mean_loss=math.fsum(r['loss'] for r in records) / len(records),
                token_accuracy=correct / tokens, documents=len(records), target_tokens=tokens)
