"""Phase 17 engine: F / S / D / O on the audited H32 complete-scheme carrier.

Only the vocabulary block changes. Core routing, rank-1 projectors, biases,
per-record clipping (long_engine.clipped_query), Gaussian noise
(long_engine.noise_scales) and carrier Adam (h32_reference.Adam) are reused
unchanged. No legacy file is modified.
"""
import math
import types
from pathlib import Path

import torch
from torch import nn

from settings import ROOT
from h32_reference import Carrier, Adam
from long_engine import clipped_query, noise_scales
from implicit_carrier_adapter import WORD, COORDINATES, LEFT, RIGHT
from shared_vocabulary import projected_embedding, projected_linear
from phase17_spec import CORE_COORDINATES, TAIL_COORDINATES, METHODS

IN = 'tail_vocabulary_coordinates_in'
OUT = 'tail_vocabulary_coordinates_out'


def convert(carrier, method):
    """Turn the installed shared A into A_in/A_out (D) or A_out only (O)."""
    if method not in ('D', 'O'):
        raise ValueError(method)
    model = carrier.model
    emb, dec = model.roberta.embeddings.word_embeddings, model.lm_head.decoder
    shared = getattr(model, COORDINATES)
    tails = [b for b in carrier.blocks if b['tail']]
    if len(tails) != 1 or tails[0]['parameter'] is not shared or tails[0]['shape'] != (8, 4):
        raise RuntimeError('Expected exactly one installed shared H32 block')
    if float(shared.detach().abs().max()) != 0:
        raise RuntimeError('Conversion is only defined at A=0')
    if emb.weight is not dec.weight or emb.weight.requires_grad:
        raise RuntimeError('Shared frozen E0 alias broken')
    del model._parameters[COORDINATES]
    out = nn.Parameter(torch.zeros_like(shared)); model.register_parameter(OUT, out)
    if method == 'D':
        inp = nn.Parameter(torch.zeros_like(shared)); model.register_parameter(IN, inp)

        def embedding_forward(module, input_ids):
            return projected_embedding(input_ids, module.weight, getattr(model, LEFT), getattr(model, IN),
                                       getattr(model, RIGHT), padding_idx=module.padding_idx)
        emb.forward = types.MethodType(embedding_forward, emb)
    else:
        # O: the input end is the ORIGINAL nn.Embedding forward on frozen E0.
        del emb.forward
        if 'forward' in emb.__dict__:
            raise RuntimeError('Input patch not removed')

    def decoder_forward(module, hidden):
        return projected_linear(hidden, module.weight, getattr(model, LEFT), getattr(model, OUT),
                                getattr(model, RIGHT), module.bias)
    dec.forward = types.MethodType(decoder_forward, dec)

    old = tails[0]; blocks = []
    for b in carrier.blocks:
        if b is not old:
            blocks.append(b); continue
        if method == 'D':
            blocks.append(dict(old, name=WORD + ':input', parameter=inp, actual_parameter_name=IN, route='input'))
        blocks.append(dict(old, name=WORD + ':output', parameter=out, actual_parameter_name=OUT, route='output'))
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
    if len(carrier.active) != len(blocks) or len({id(p) for p in carrier.active}) != len(blocks):
        raise RuntimeError('Duplicate/frozen active parameter after conversion')
    carrier.implicit_word_info = dict(carrier.implicit_word_info, mode=f'phase17 {method}',
                                      actual_parameter_names=[IN, OUT] if method == 'D' else [OUT],
                                      input_end='E0+Q A_in R^T' if method == 'D' else 'E0 (unchanged)',
                                      output_end='E0+Q A_out R^T')
    carrier.check_frozen()


class Engine:
    def __init__(self, net, row, loss_fn):
        method = row['method']
        if method not in METHODS:
            raise ValueError(method)
        self.model, self.method, self.row = net, method, row
        self.sigma, self.divisor = float(row['sigma']), int(row['divisor'])
        if float(row['C']) != .5:
            raise ValueError('Phase 17 uses C=0.5 only')
        arm = 'F' if method == 'F' else 'H32'
        self.arm = arm
        self.core_noise, self.tail_noise = noise_scales(arm, self.sigma)
        geometry = ROOT / row['geometry_dir']
        self.carrier = Carrier(net, row['seed'], arm, tail_scale=1. if arm == 'F' else float(row['tail_scale']),
                               geometry_dir=geometry, dynamic_inventory=True, loss_fn=loss_fn)
        if method in ('D', 'O'):
            convert(self.carrier, method)
        self.optimizer = Adam(self.carrier, row['learning_rate'], row['tail_learning_rate'], divisor=self.divisor)
        self.mask = self.carrier.tail_mask
        self.device = self.mask.device
        self.total_coordinates = int(self.mask.numel())
        self.tail_size = int(self.mask.sum())
        self.core_coordinates = self.total_coordinates - self.tail_size
        self.parameter_coordinates = sum(p.numel() for p in self.carrier.active)
        if (self.core_coordinates, self.tail_size) != (CORE_COORDINATES, TAIL_COORDINATES[method]):
            raise RuntimeError(f'DP coordinate inventory {self.core_coordinates}+{self.tail_size}')
        actual = {id(p) for p in net.parameters() if p.requires_grad}
        if actual != {id(p) for p in self.carrier.active}:
            raise RuntimeError('Active parameter inventory differs from carrier')
        self.sums, self.step_count = None, 0

    def manifest(self):
        return self.carrier.manifest()

    def record_query(self, record, dropout_seed):
        torch.manual_seed(int(dropout_seed))
        raw = self.carrier.raw_gradient(record)
        return clipped_query(raw, self.mask, self.arm, self.carrier.tail_scale)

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
            noise = streams.noise((int(mask.sum()),), self.device, std, tail=tail)
            if noise.shape != self.sums[mask].shape:
                raise RuntimeError('Gaussian shape mismatch')
            self.sums[mask] += noise
            self.optimizer.update(self.sums, tail=tail, divisor=self.divisor)
        self.sums = None
        self.step_count += 1
        self.carrier.check_frozen()
        if self.optimizer.state[False]['count'] != self.step_count:
            raise RuntimeError('Core optimizer clock differs')
        if self.optimizer.state[True]['count'] != (0 if self.method == 'F' else self.step_count):
            raise RuntimeError('Tail optimizer clock differs')
        info = dict(gaussian_events=1, core_noise_events=1, tail_noise_events=int(self.tail_noise is not None),
                    optimizer_step=self.step_count, divisor=self.divisor, noise_multiplier=self.sigma,
                    noise_core=self.core_noise, noise_tail=self.tail_noise,
                    learning_rate=self.optimizer.rates[False],
                    tail_learning_rate=self.optimizer.rates[True] if self.method != 'F' else None,
                    tail_coordinates=self.tail_size, protected_coordinates=self.total_coordinates)
        return info

    def check_frozen(self):
        self.carrier.check_frozen()

    def trainable_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad}


def build(net, row, loss_fn):
    return Engine(net, row, loss_fn)
