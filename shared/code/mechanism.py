"""Reference mechanism: one autograd call per record; no private grad hooks.

The raw delayed buffer is owned only by the loop, never by the model or Adam.
All optimizer state is a function of protected queries. The sampler is separate
from independent core/tail CSPRNG streams and the public projector stream.
"""
import math
import torch
from common import B, C, N, LOCKED, read_csv


class Streams:
    def __init__(self, test_seed=None):
        self.testing = test_seed is not None
        if self.testing:
            self.sample = torch.Generator().manual_seed(test_seed)
            self.core = torch.Generator().manual_seed(test_seed+1)
            self.tail = torch.Generator().manual_seed(test_seed+2)
        else:
            import torchcsprng
            self.sample, self.core, self.tail = [torchcsprng.create_random_device_generator('/dev/urandom') for _ in range(3)]

    def schedule(self, arm):
        mode, m = arm['mode'], arm['m']
        if mode in ('delayed', 'allocated_frequent'):
            selected = torch.rand(N, generator=self.sample) < m*B/N
            assignments = torch.randint(m, (N,), generator=self.sample)
            batches = [torch.where(selected & (assignments == j))[0].tolist() for j in range(m)]
            flat = sum(batches, [])
            if len(flat) != len(set(flat)): raise RuntimeError('Duplicate record within allocation block')
            return batches
        prob = m*B/N if mode == 'big_batch' else B/N
        return [torch.where(torch.rand(N, generator=self.sample)<prob)[0].tolist()]

    def noise(self, shape, device, std, tail=False):
        from opacus.optimizers.optimizer import _generate_noise
        gen = self.tail if tail else self.core
        ref = torch.empty(shape, dtype=torch.float64, device='cpu' if self.testing else device)
        return _generate_noise(std=std, reference=ref, generator=gen,
                               secure_mode=not self.testing).to(device)


def clip_record(vector, tail_mask, kappa):
    if not torch.isfinite(vector).all(): raise RuntimeError('Invalid record gradient')
    if kappa == 0: vector[tail_mask] = 0
    margin = 8*torch.finfo(vector.dtype).eps
    vector.mul_(min(1., C*(1-margin)/max(float(vector.double().norm()), 1e-30)))
    if kappa < 1:
        vector[tail_mask] *= min(1., kappa*C*(1-margin)/max(float(vector[tail_mask].double().norm()), 1e-30))
    if float(vector.double().norm()) > C or float(vector[tail_mask].double().norm()) > kappa*C:
        raise RuntimeError('Clipping implementation violated its public bound')
    return vector


class Carrier:
    def __init__(self, model, seed, frozen=False):
        from dpgrape.rand_projector_dp import RandProjectorDP
        self.model = model
        actual = dict(model.named_parameters())
        rows = read_csv(LOCKED/'carrier_manifest.csv')
        projected = sorted(read_csv(LOCKED/'projected_manifest.csv'),key=lambda x:int(x['projector_index']))
        excluded = {'roberta.pooler.dense.weight', 'roberta.pooler.dense.bias', 'classifier.weight', 'classifier.bias'}
        if set(actual) != {r['parameter_name'] for r in rows} | excluded:
            raise RuntimeError('Uncovered canonical parameters')
        if model.roberta.embeddings.word_embeddings.weight is not model.lm_head.decoder.weight:
            raise RuntimeError('Tied embedding/head is not canonical')
        if model.lm_head.bias is not model.lm_head.decoder.bias:
            raise RuntimeError('Tied bias is not canonical')
        for p in actual.values(): p.requires_grad_(False)
        self.blocks, offset = [], 0
        for r in rows:
            p = actual[r['parameter_name']]
            if list(p.shape) != list(map(int, r['shape'].split('x'))): raise RuntimeError('Shape contract changed')
            if r['requires_grad'] != 'True': continue
            tail = r['category'] == 'large_tail'
            p.requires_grad_(not (frozen and tail))
            size = int(r['carrier_coordinates'])
            self.blocks.append(dict(name=r['parameter_name'], parameter=p, tail=tail,
                start=offset, end=offset+size, projected=r['assigned_rank']=='1',
                shape=(max(p.shape),1) if r['assigned_rank']=='1' else tuple(p.shape)))
            offset += size
        if len(self.blocks) != 175 or offset != 316338 or sum(b['tail'] for b in self.blocks)!=3:
            raise RuntimeError('Full carrier inventory changed')
        self.device = next(model.parameters()).device
        self.tail_mask = torch.zeros(offset, device=self.device, dtype=torch.bool)
        for b in self.blocks:
            if b['tail']: self.tail_mask[b['start']:b['end']] = True
        if int(self.tail_mask.sum()) != 51801: raise RuntimeError('Tail coverage changed')
        self.active_blocks = [b for b in self.blocks if b['parameter'].requires_grad]
        self.active = [b['parameter'] for b in self.active_blocks]
        if len({id(p) for p in self.active}) != len(self.active): raise RuntimeError('Alias counted twice')
        self.projectors, self.projector_seeds = {}, {}
        rng = torch.Generator().manual_seed(10000+seed)
        for row in projected:
            name = row['parameter_name']; p = actual[name]
            obj = RandProjectorDP(rank=1, rand_type='gaussian', scale=1., proj_type='std',
                nested=True,max_rank=24,projection_scale_mode='fixed_reference',projection_reference_rank=16)
            obj.update_seed(generator=rng); obj.generate(p.shape,p.dtype,p.device)
            self.projectors[name] = obj; self.projector_seeds[name] = int(obj.seed)
        self.frozen_versions = {n:p._version for n,p in actual.items() if not p.requires_grad}

    def gradient(self, batch, kappa):
        loss = self.model(**batch)[0]
        # autograd merges both tied paths BEFORE any projection or norm.
        grads = torch.autograd.grad(loss, self.active, allow_unused=False)
        vector = torch.zeros(self.tail_mask.numel(), device=self.device)
        for b, grad in zip(self.active_blocks, grads):
            if b['projected']:
                grad = self.projectors[b['name']].project(grad, batch=False)
                if grad.shape[0] == 1: grad = grad.t()
            vector[b['start']:b['end']] = grad.detach().reshape(-1)
        del grads, loss
        return clip_record(vector, self.tail_mask, kappa)

    def check_frozen(self):
        current = dict(self.model.named_parameters())
        if any(current[n]._version != version for n,version in self.frozen_versions.items()):
            raise RuntimeError('Frozen parameter was modified')

    def manifest(self):
        return [dict((k,v) for k,v in b.items() if k!='parameter') for b in self.blocks]


class Adam:
    """S7 Adam equations in carrier space; separate public clocks for groups.

    At a delayed update with span s: beta <- beta**s, lr <- s*lr by default.
    This matches the decay time and learning-rate sum, NOT an exact equivalence
    to s nonlinear Adam steps. Two preregistered ablations change those choices.
    """
    def __init__(self, carrier, arm):
        self.carrier, self.arm = carrier, arm
        self.state = {}
        for tail in [False, True]:
            mask = carrier.tail_mask if tail else ~carrier.tail_mask
            length = int(mask.sum())
            self.state[tail] = dict(first=torch.zeros(length,device=carrier.device),
                                   second=torch.zeros(length,device=carrier.device), count=0)

    @torch.no_grad()
    def update(self, query, *, tail, divisor, span):
        c = self.carrier; mask = c.tail_mask if tail else ~c.tail_mask
        value = (query[mask]/divisor).float()
        if not torch.isfinite(value).all(): raise RuntimeError('Invalid protected query')
        s = self.state[tail]; s['count'] += 1
        clock = span if self.arm.get('beta_clock',True) else 1
        b1, b2 = .9**clock, .999**clock
        lr = .0005 * (span if self.arm.get('lr_clock',True) else 1)
        s['first'].mul_(b1).add_(value, alpha=1-b1)
        s['second'].mul_(b2).addcmul_(value, value, value=1-b2)
        step_size = lr*math.sqrt(1-b2**s['count'])/(1-b1**s['count'])
        direction = s['first']/(s['second'].sqrt()+1e-8)
        full = torch.zeros_like(query, dtype=torch.float32)
        full[mask] = direction
        update_sq = torch.zeros((),device=c.device,dtype=torch.float64)
        for b in c.blocks:
            if b['tail'] != tail: continue
            d = full[b['start']:b['end']].reshape(b['shape'])
            if b['projected']:
                d = c.projectors[b['name']].project_back(d)
                if d.shape != b['parameter'].shape: d = d.t()
            b['parameter'].add_(d,alpha=-step_size)
            update_sq += d.double().square().sum()*step_size**2
        return dict(update_l2=math.sqrt(float(update_sq)), optimizer_group_step=s['count'],
                    optimizer_span=span, learning_rate=lr, betas=[b1,b2])
