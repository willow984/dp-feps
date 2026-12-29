"""G13 engine (2026-11-28, Claude; notes/G13_消融实验_清单与设计_20261128.md): RoBERTa-base PubMed, the fixed rank-1 core, one
vocabulary treatment per row.

row['arm']:   'F' frozen | 'H' H32 family | 'Ew' full-dimension shared embedding
row['route']: 'S' shared A (H32) | 'O' output end only | 'D' separate A_in / A_out | 'I' input end only (H only)
row['k'], row['r'], row['geometry_dir'], row['q_file'], row['r_file']: the two-axis subspace (route S: any k x r, any geometry file)
row['sigma'] = 0 with row['nonprivate'] = True: the non-private reference (clipping kept, no noise).

Reused unchanged: phase19 RankCarrier (F and route S), h32_reference.Carrier (Ew; routes O / D / I start from its 8 x 4 H32 install),
phase17 convert (O, D), legacy phase-6 clipped_query and noise_scales at C = 0.5, h32_reference.Adam. New: convert_input (I) and the
sigma = 0 branch of finish_step.
"""
import math
import types
import torch
from torch import nn

from settings import ROOT
from h32_reference import Carrier, Adam
from phase19_engine import RankCarrier, clipped_query, noise_scales
from phase17_engine import convert, IN
from implicit_carrier_adapter import WORD, COORDINATES, LEFT, RIGHT
from shared_vocabulary import projected_embedding
from dual_privacy import ball

CORE = {'roberta-base': 264537, 'roberta-large': 618585}   # fixed rank-1 core coordinates (phase 17 / 22); roberta-large: G13c
VOCAB = {'roberta-base': 50265 * 768, 'roberta-large': 50265 * 1024}


def convert_input(carrier):
    """Turn the installed shared A into A_in only: input end E0 + Q A_in R^T, output end the original decoder on frozen E0."""
    model = carrier.model
    emb, dec = model.roberta.embeddings.word_embeddings, model.lm_head.decoder
    shared = getattr(model, COORDINATES)
    tails = [b for b in carrier.blocks if b['tail']]
    if len(tails) != 1 or tails[0]['parameter'] is not shared or tails[0]['shape'] != (8, 4) or float(shared.detach().abs().max()) != 0:
        raise RuntimeError('Expected exactly one installed shared H32 block at A = 0')
    del model._parameters[COORDINATES]
    inp = nn.Parameter(torch.zeros_like(shared)); model.register_parameter(IN, inp)

    def embedding_forward(module, input_ids):
        return projected_embedding(input_ids, module.weight, getattr(model, LEFT), getattr(model, IN),
                                   getattr(model, RIGHT), padding_idx=module.padding_idx)
    emb.forward = types.MethodType(embedding_forward, emb)
    del dec.forward
    if 'forward' in dec.__dict__:
        raise RuntimeError('Output patch not removed')
    old = tails[0]
    blocks = [dict(old, name=WORD + ':input', parameter=inp, actual_parameter_name=IN, route='input') if b is old else b for b in carrier.blocks]
    offset = 0
    for b in blocks:
        b['start'] = offset; offset += math.prod(b['shape']); b['end'] = offset
    carrier.blocks = blocks
    carrier.tail_mask = torch.zeros(offset, dtype=torch.bool, device=carrier.device)
    for b in blocks:
        if b['tail']:
            carrier.tail_mask[b['start']:b['end']] = True
    carrier.active_blocks = [b for b in blocks if b['parameter'].requires_grad]
    carrier.active = [b['parameter'] for b in carrier.active_blocks]
    carrier.implicit_word_info = dict(carrier.implicit_word_info, mode='G13 I', actual_parameter_names=[IN],
                                      input_end='E0+Q A_in R^T', output_end='E0 (unchanged)')
    carrier.check_frozen()


class Engine:
    def __init__(self, net, row, loss_fn):
        arm, route = row['arm'], row['route']
        if arm not in ('F', 'H', 'Ew') or route not in ('S', 'O', 'D', 'I') or (arm != 'H' and route != 'S'):
            raise ValueError((arm, route))
        self.model, self.row, self.method, self.arm = net, row, row['method'], arm
        self.sigma, self.divisor, self.C = float(row['sigma']), int(row['divisor']), float(row['C'])
        if self.C != .5:
            raise ValueError('G13 uses C = 0.5')
        self.rule = 'F' if arm == 'F' else 'H32'
        if self.sigma > 0:
            self.core_noise, self.tail_noise = noise_scales(self.rule, self.sigma, self.C)
        elif self.sigma == 0 and row['nonprivate']:
            self.core_noise, self.tail_noise = 0., (None if arm == 'F' else 0.)
        else:
            raise ValueError('sigma = 0 only for declared non-private rows')
        if arm == 'F' or route == 'S':
            self.carrier = RankCarrier(net, row['seed'], 'F' if arm == 'F' else 'H32', k=row['k'] or 8, r=row['r'] or 4,
                                       tail_scale=1. if arm == 'F' else float(row['tail_scale']), geometry_dir=ROOT / row['geometry_dir'],
                                       q_file=row['q_file'], r_file=row['r_file'], loss_fn=loss_fn) if arm != 'Ew' else None
        if arm == 'Ew':
            self.carrier = Carrier(net, row['seed'], 'Ew', tail_scale=float(row['tail_scale']), dynamic_inventory=True, loss_fn=loss_fn)
        elif arm == 'H' and route != 'S':
            if (row['k'], row['r'], row['q_file'], row['r_file']) != (8, 4, 'public_left_q8.pt', 'public_right_r4.pt'):
                raise ValueError('Routes O / D / I use the locked 8 x 4 public geometry')
            self.carrier = Carrier(net, row['seed'], 'H32', tail_scale=float(row['tail_scale']), geometry_dir=ROOT / row['geometry_dir'],
                                   dynamic_inventory=True, loss_fn=loss_fn)
            convert(self.carrier, route) if route in ('O', 'D') else convert_input(self.carrier)
        self.optimizer = Adam(self.carrier, row['learning_rate'], row['tail_learning_rate'], divisor=self.divisor)
        self.mask = self.carrier.tail_mask; self.device = self.mask.device
        self.total_coordinates = int(self.mask.numel()); self.tail_size = int(self.mask.sum())
        self.core_coordinates = self.total_coordinates - self.tail_size
        self.parameter_coordinates = sum(p.numel() for p in self.carrier.active)
        expected_tail = 0 if arm == 'F' else VOCAB[row['model_name']] if arm == 'Ew' else row['k'] * row['r'] * (2 if route == 'D' else 1)
        if (self.core_coordinates, self.tail_size) != (CORE[row['model_name']], expected_tail):
            raise RuntimeError(f'DP coordinate inventory {self.core_coordinates}+{self.tail_size}')
        if {id(p) for p in net.parameters() if p.requires_grad} != {id(p) for p in self.carrier.active}:
            raise RuntimeError('Active parameter inventory differs from carrier')
        self.sums, self.step_count = None, 0

    def manifest(self):
        return self.carrier.manifest()

    def record_query(self, record, dropout_seed):
        torch.manual_seed(int(dropout_seed))
        raw = self.carrier.raw_gradient(record); clip = self.row.get('clip')
        if clip is None:
            return clipped_query(raw, self.mask, self.rule, self.carrier.tail_scale, self.C)
        # G13b clipping variants (H arm): 'split' = tail cap f C and core cap sqrt(C^2 - (f C)^2); 'joint' = one ball of radius C on (core, s * tail)
        value = raw.double(); value[self.mask] *= self.carrier.tail_scale
        if clip['mode'] == 'split':
            tail_cap = clip['tail_fraction'] * self.C
            value[~self.mask] = ball(value[~self.mask], math.sqrt(self.C ** 2 - tail_cap ** 2)); value[self.mask] = ball(value[self.mask], tail_cap)
        else:
            value = ball(value, self.C)
        assert bool(torch.isfinite(value).all()) and float(value.norm()) <= self.C   # privacy: per-record norm <= C
        return value

    def begin_step(self):
        if self.sums is not None:
            raise RuntimeError('Uncommitted logical step')
        self.carrier.check_frozen()
        self.sums = torch.zeros(self.total_coordinates, device=self.device, dtype=torch.float64)

    def accumulate(self, record, dropout_seed):
        self.sums.add_(self.record_query(record, dropout_seed))

    @torch.no_grad()
    def finish_step(self, streams):
        if self.sums is None:
            raise RuntimeError('No logical step')
        self.carrier.check_frozen()
        for tail, std in [(False, self.core_noise), (True, self.tail_noise)]:
            if std is None:
                continue
            mask = self.mask if tail else ~self.mask
            if std > 0:
                noise = streams.noise((int(mask.sum()),), self.device, std, tail=tail)
                if noise.shape != self.sums[mask].shape:
                    raise RuntimeError('Gaussian shape mismatch')
                self.sums[mask] += noise
            self.optimizer.update(self.sums, tail=tail, divisor=self.divisor)
        self.sums = None; self.step_count += 1; self.carrier.check_frozen()
        if self.optimizer.state[False]['count'] != self.step_count or \
                self.optimizer.state[True]['count'] != (0 if self.arm == 'F' else self.step_count):
            raise RuntimeError('Optimizer clock differs')
        return dict(gaussian_events=1, core_noise_events=1, tail_noise_events=int(self.tail_noise is not None),
                    optimizer_step=self.step_count, divisor=self.divisor, noise_multiplier=self.sigma, clip_C=self.C,
                    noise_core=self.core_noise, noise_tail=self.tail_noise, learning_rate=self.optimizer.rates[False],
                    tail_learning_rate=self.optimizer.rates[True] if self.arm != 'F' else None, nonprivate=bool(self.row['nonprivate']),
                    tail_coordinates=self.tail_size, protected_coordinates=self.total_coordinates)

    def check_frozen(self):
        self.carrier.check_frozen()

    def small_state(self):
        """Vocabulary coefficients and bias vectors only; the core weights and the Ew embedding matrix are not saved."""
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters()
                if p.requires_grad and (n.endswith('.bias') or n.startswith(COORDINATES))}

    def trainable_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad}


def build(net, row, loss_fn):
    return Engine(net, row, loss_fn)
