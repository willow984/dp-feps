"""F/H32/Ew with one canonical shared vocabulary and identical core routing."""
import math
from pathlib import Path
import torch
from settings import OLD, protocol
from mechanism import Carrier as ReferenceCarrier
from projectors import TensorProductProjector
from implicit_carrier_adapter import install_implicit_word_tail, WORD
from pubmed_v1.mlm import mlm_record_loss

OMITTED = {'roberta.embeddings.position_embeddings.weight', 'lm_head.dense.weight'}


class Carrier(ReferenceCarrier):
    def __init__(self, model, seed, arm, *, tail_scale, geometry_dir=None,
                 dynamic_inventory=False, loss_fn=None, clip=.5):
        self.clip_C = float(clip)
        if not math.isfinite(self.clip_C) or self.clip_C <= 0:
            raise ValueError("Positive finite clipping bound required")
        self.loss_fn = loss_fn or mlm_record_loss
        if arm not in ('F', 'H32', 'Ew'):
            raise ValueError('This launch supports the three primary methods only: ' + arm)
        # Generate every original-style projector before changing tail routes.
        # Legacy experiments keep their byte-identical CSV path. The explicit
        # dynamic path admits only the audited RoBERTa MLM structure below.
        self.dynamic_inventory = bool(dynamic_inventory)
        if self.dynamic_inventory:
            self._initialize_roberta(model, seed)
        else:
            super().__init__(model, seed, frozen=False)
        self.arm, self.tail_scale = arm, float(tail_scale)
        if arm != 'F' and (not math.isfinite(self.tail_scale) or self.tail_scale <= 0):
            raise ValueError('A fixed positive public tail scale is required')
        core_before = [(b['name'], b['shape'], b['projected']) for b in self.blocks if not b['tail']]
        self.removed_tail_blocks = []
        retained = []
        for b in self.blocks:
            if b['name'] in OMITTED or (b['name'] == WORD and arm == 'F'):
                b['parameter'].requires_grad_(False)
                self.frozen_versions[b['name']] = b['parameter']._version
                self.removed_tail_blocks.append(b['name'])
                continue
            if b['name'] == WORD:
                if arm == 'Ew':
                    b.update(shape=tuple(b['parameter'].shape), projected=False,
                             actual_parameter_name=WORD, canonical_full_shared_gradient=True)
                else:
                    geometry = Path(geometry_dir) if geometry_dir is not None else OLD/'pubmed_v1/geometry'
                    q = torch.load(geometry/'public_left_q8.pt', map_location='cpu', weights_only=True)
                    r = torch.load(geometry/'public_right_r4.pt', map_location='cpu', weights_only=True)
                    self.projectors[WORD] = TensorProductProjector(q, r)
                    b['shape'] = (8, 4)
            retained.append(b)
        self.blocks = retained
        offset = 0
        for b in self.blocks:
            b['start'] = offset
            offset += math.prod(b['shape'])
            b['end'] = offset
        self.tail_mask = torch.zeros(offset, dtype=torch.bool, device=self.device)
        for b in self.blocks:
            if b['tail']: self.tail_mask[b['start']:b['end']] = True
        self.active_blocks = [b for b in self.blocks if b['parameter'].requires_grad]
        self.active = [b['parameter'] for b in self.active_blocks]
        self.implicit_word_info = install_implicit_word_tail(self) if arm == 'H32' else None
        expected = {'F': 0, 'H32': 32, 'Ew': model.roberta.embeddings.word_embeddings.weight.numel()}[arm]
        expected_core = self.expected_core_coordinates if self.dynamic_inventory else 264537
        if (int(self.tail_mask.sum()), int((~self.tail_mask).sum())) != (expected, expected_core):
            raise RuntimeError('Coordinate inventory changed')
        if core_before != [(b['name'], b['shape'], b['projected']) for b in self.blocks if not b['tail']]:
            raise RuntimeError('Core routing changed')
        if len(self.active) != len(self.blocks) or len({id(p) for p in self.active}) != len(self.active):
            raise RuntimeError('Duplicate or frozen optimizer parameter')
        self.check_frozen()

    def _initialize_roberta(self, model, seed):
        """Extend the existing rank-1/bias rules by validated model dimensions.

        This does not replace core weights with adapters. As in the reference,
        their full gradients are projected into rank-1 optimizer coordinates.
        Every active bias, including the canonical tied decoder bias, retains
        all of its coordinates. Other nonbias weights remain frozen.
        """
        from dpgrape.rand_projector_dp import RandProjectorDP
        actual = dict(model.named_parameters())
        if (model.roberta.embeddings.word_embeddings.weight is not model.lm_head.decoder.weight
                or model.lm_head.bias is not model.lm_head.decoder.bias):
            raise RuntimeError('Canonical shared vocabulary or bias is broken')
        config = model.config
        h, v, intermediate, layers = (int(config.hidden_size), int(config.vocab_size),
                                      int(config.intermediate_size), int(config.num_hidden_layers))
        shapes = {
            WORD: (v, h),
            'roberta.embeddings.position_embeddings.weight': (int(config.max_position_embeddings), h),
            'roberta.embeddings.token_type_embeddings.weight': (int(config.type_vocab_size), h),
            'roberta.embeddings.LayerNorm.weight': (h,),
            'roberta.embeddings.LayerNorm.bias': (h,),
            'lm_head.bias': (v,), 'lm_head.dense.weight': (h, h),
            'lm_head.dense.bias': (h,), 'lm_head.layer_norm.weight': (h,),
            'lm_head.layer_norm.bias': (h,),
        }
        weight_suffixes = ('attention.self.query', 'attention.self.key', 'attention.self.value',
                           'attention.output.dense', 'intermediate.dense', 'output.dense')
        projected_core = []
        for layer in range(layers):
            prefix = f'roberta.encoder.layer.{layer}.'
            for suffix in weight_suffixes:
                shape = ((intermediate, h) if suffix == 'intermediate.dense'
                         else (h, intermediate) if suffix == 'output.dense' else (h, h))
                name = prefix+suffix+'.weight'
                projected_core.append(name)
                shapes[name] = shape
                shapes[prefix+suffix+'.bias'] = (shape[0],)
            for suffix in ('attention.output.LayerNorm', 'output.LayerNorm'):
                shapes[prefix+suffix+'.weight'] = (h,)
                shapes[prefix+suffix+'.bias'] = (h,)
        # The historical prompting wrapper owns these unused frozen modules;
        # standard HF MLM models do not. No other uncovered parameter is legal.
        optional_excluded = {'roberta.pooler.dense.weight', 'roberta.pooler.dense.bias',
                             'classifier.weight', 'classifier.bias'}
        if set(actual)-optional_excluded != set(shapes):
            raise RuntimeError('Uncovered RoBERTa parameters: '+repr({
                'missing': sorted(set(shapes)-set(actual)),
                'unexpected': sorted(set(actual)-set(shapes)-optional_excluded)}))
        for name, shape in shapes.items():
            if tuple(actual[name].shape) != shape:
                raise RuntimeError('Model shape contract changed: '+name)
        if len(model.roberta.encoder.layer) != layers:
            raise RuntimeError('Encoder depth differs from model config')
        for p in actual.values():
            p.requires_grad_(False)
        tails = {WORD, *OMITTED}
        projected_names = projected_core+[WORD, 'roberta.embeddings.position_embeddings.weight',
                                          'lm_head.dense.weight']
        projected_set = set(projected_names)
        self.model, self.blocks, offset = model, [], 0
        for name, p in actual.items():
            if name in optional_excluded:
                continue
            projected = name in projected_set
            if not projected and not name.endswith('.bias'):
                continue
            p.requires_grad_(True)
            shape = (max(p.shape), 1) if projected else tuple(p.shape)
            size = math.prod(shape)
            self.blocks.append(dict(name=name, parameter=p, tail=name in tails,
                start=offset, end=offset+size, projected=projected, shape=shape))
            offset += size
        self.expected_core_coordinates = layers*(11*h+3*intermediate)+3*h+v
        actual_core = sum(b['end']-b['start'] for b in self.blocks if not b['tail'])
        if actual_core != self.expected_core_coordinates:
            raise RuntimeError('Dynamic core coordinate inventory differs')
        self.device = next(model.parameters()).device
        self.projectors, self.projector_seeds = {}, {}
        rng = torch.Generator().manual_seed(10000+int(seed))
        for name in projected_names:
            p = actual[name]
            obj = RandProjectorDP(rank=1, rand_type='gaussian', scale=1., proj_type='std',
                nested=True, max_rank=24, projection_scale_mode='fixed_reference',
                projection_reference_rank=16)
            obj.update_seed(generator=rng)
            obj.generate(p.shape, p.dtype, p.device)
            self.projectors[name], self.projector_seeds[name] = obj, int(obj.seed)
        self.frozen_versions = {n: p._version for n, p in actual.items() if not p.requires_grad}

    def raw_gradient(self, record):
        loss = getattr(self,'loss_fn',mlm_record_loss)(self.model, record)
        gradients = torch.autograd.grad(loss, self.active, allow_unused=False)
        vector = torch.zeros(self.tail_mask.numel(), device=self.device)
        for b, gradient in zip(self.active_blocks, gradients):
            if b['projected']:
                gradient = self.projectors[b['name']].project(gradient, batch=False)
                if gradient.shape[0] == 1: gradient = gradient.t()
            vector[b['start']:b['end']] = gradient.detach().reshape(-1)
        return vector

    def clip(self, vector):
        if not torch.isfinite(vector).all():
            raise RuntimeError('Nonfinite record gradient')
        if self.arm != 'F': vector[self.tail_mask] *= self.tail_scale
        margin = 8 * torch.finfo(vector.dtype).eps
        factor = self.clip_C / .5
        for tail, cap in [(False, self.clip_C if self.arm == 'F' else (.5*math.sqrt(.99))*factor), (True, .05*factor)]:
            mask = self.tail_mask if tail else ~self.tail_mask
            if not int(mask.sum()): continue
            part = vector[mask]
            vector[mask] = part * min(1., cap*(1-margin)/max(float(part.double().norm()), 1e-30))
        if (not torch.isfinite(vector).all() or float(vector.double().norm()) > self.clip_C
                or float(vector[self.tail_mask].double().norm()) > .05*factor):
            raise RuntimeError('Joint clipping bound violated')
        return vector

    def gradient(self, record):
        return self.clip(self.raw_gradient(record))

    def refresh_frozen_versions(self):
        actual = dict(self.model.named_parameters())
        self.frozen_versions = {n: actual[n]._version for n in self.frozen_versions}


class Adam:
    """Existing carrier Adam equations with explicit chosen core and tail rates."""
    def __init__(self, carrier, core_lr, tail_lr, divisor=256):
        self.carrier = carrier
        if divisor not in (64, 256): raise ValueError('Undeclared fixed divisor')
        self.divisor = divisor
        self.rates = {False: float(core_lr), True: float(tail_lr or core_lr)}
        if any(not math.isfinite(v) or v <= 0 for v in self.rates.values()):
            raise ValueError('Invalid learning rate')
        self.state = {}
        for tail in [False, True]:
            length = int((carrier.tail_mask if tail else ~carrier.tail_mask).sum())
            self.state[tail] = dict(first=torch.zeros(length,device=carrier.device),
                                   second=torch.zeros(length,device=carrier.device),count=0)

    @torch.no_grad()
    def update(self, query, *, tail, divisor=256):
        c = self.carrier
        if query.shape != c.tail_mask.shape or divisor != self.divisor:
            raise ValueError('Query shape or fixed divisor changed')
        mask = c.tail_mask if tail else ~c.tail_mask
        value = (query[mask]/divisor).float()
        if not value.numel() or not torch.isfinite(value).all():
            raise RuntimeError('Empty or nonfinite protected update')
        s = self.state[tail]; s['count'] += 1
        b1, b2 = .9**4, .999**4
        s['first'].mul_(b1).add_(value, alpha=1-b1)
        s['second'].mul_(b2).addcmul_(value, value, value=1-b2)
        step_size = self.rates[tail]*math.sqrt(1-b2**s['count'])/(1-b1**s['count'])
        direction = s['first']/(s['second'].sqrt()+1e-8)
        cursor = 0
        for b in c.blocks:
            if b['tail'] != tail: continue
            length = b['end']-b['start']
            d = direction[cursor:cursor+length].reshape(b['shape']);cursor += length
            if b['projected']:
                d = c.projectors[b['name']].project_back(d)
                if d.shape != b['parameter'].shape: d = d.t()
            if not b['parameter'].requires_grad: raise RuntimeError('Frozen update attempted')
            b['parameter'].add_(d, alpha=-step_size)
        if cursor != value.numel(): raise RuntimeError('Optimizer inventory mismatch')
        return dict(optimizer_group_step=s['count'], learning_rate=self.rates[tail], betas=[b1,b2])
