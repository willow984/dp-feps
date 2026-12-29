"""RoBERTa masked-LM methods with G14-compatible per-record objectives."""
import math

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F
from transformers import RobertaForMaskedLM

from g16_common import model_path
from g16_model import TokenModel

WORD = 'T:roberta.embeddings.word_embeddings.weight'


class RobertaDP(TokenModel):
    def __init__(self, method, row):
        self.method = method
        self.core_method = method = 'feps' if method == 'frozen' else method.removesuffix('_feps')
        self.has_tail = self.method == 'feps' or self.method.endswith('_feps')
        self.net = RobertaForMaskedLM.from_pretrained(model_path(row['model']), local_files_only=True,
                                                       torch_dtype=torch.float32, attn_implementation='eager').cuda()
        self.net.requires_grad_(False)
        self.E0 = self.net.roberta.embeddings.word_embeddings.weight
        if self.net.lm_head.decoder.weight is not self.E0:
            raise ValueError('RoBERTa embeddings must be tied')
        self.V, self.h = self.E0.shape
        dev = self.E0.device
        self.linears = {f'roberta.encoder.{name}': mod for name, mod in self.net.roberta.encoder.named_modules()
                        if isinstance(mod, nn.Linear)}
        self.theta, self.group, self.mult, self.adapt, self.proj = {}, {}, {}, {}, {}
        self.projector_seeds = torch.Generator().manual_seed(row['init_seed'] + (10000 if method == 'feps' else 0))
        lora_init = torch.Generator(device=dev).manual_seed(20000 + row['init_seed'])
        for name, param in self.net.named_parameters():
            if self.has_tail and 'T:' + name == WORD:
                continue
            if (method == 'adam' or (method == 'grape' and name.removesuffix('.weight') not in self.linears)
                    or (method == 'feps' and name.endswith('.bias'))):
                self._add('T:' + name, param.detach().clone(), 'block')
        for name, layer in self.linears.items():
            out_dim, in_dim = layer.weight.shape
            if method == 'lora' and name.endswith(('.query', '.value')):
                a = torch.empty(8, in_dim, device=dev)
                nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=lora_init)
                self._add(f'L:{name}:A', a, 'block')
                self._add(f'L:{name}:B', torch.zeros(out_dim, 8, device=dev), 'block')
            elif method in ('grape', 'feps'):
                right = out_dim >= in_dim
                self.adapt[name] = right
                if method == 'grape':
                    self.proj[name] = self._projector(layer)
                    self._add(f'U:{name}', torch.zeros((out_dim, 16) if right else (16, in_dim), device=dev), 'block')
                else:
                    p = self._rank_one_direction(layer)
                    self._add(f'D:{name}', torch.zeros(out_dim if right else in_dim, device=dev), 'block')
                    self._add(f'P:{name}', p, 'block', row['p_lr_multiplier'])
            layer.forward = self._linear_forward(name, layer.forward)
        if self.has_tail:
            self._geometry(row)
        self._dropout(row)

    def _projector(self, layer):
        o, i = layer.weight.shape
        seed = int(torch.randint(0, 2**32, (1,), generator=self.projector_seeds))
        g = torch.Generator(device=self.E0.device).manual_seed(seed)
        return torch.normal(0., 1. / 16, (16, i) if o >= i else (o, 16),
                            device=self.E0.device, generator=g)

    def _rank_one_direction(self, layer):
        """GOAL's nested Gaussian projector: rank 1 of 24, scaled by reference rank 16."""
        o, i = layer.weight.shape
        seed = int(torch.randint(0, 2**32, (1,), generator=self.projector_seeds))
        g = torch.Generator(device=self.E0.device).manual_seed(seed)
        canonical = torch.normal(0., 1., (24, i) if o >= i else (o, 24),
                                 device=self.E0.device, generator=g)
        return (canonical[0] if o >= i else canonical[:, 0]) / 16

    def _linear_forward(self, name, original):
        def forward(x):
            y = original(x)
            t = self.cur
            if self.core_method == 'lora' and name.endswith(('.query', '.value')):
                return y + (x @ t[f'L:{name}:A'].T @ t[f'L:{name}:B'].T) * 2.
            if self.core_method == 'grape':
                u, p = t[f'U:{name}'], self.proj[name]
                return y + (x @ p.T @ u.T if self.adapt[name] else x @ u.T @ p.T)
            if self.core_method == 'feps':
                d, p = t[f'D:{name}'], t[f'P:{name}']
                return y + ((x @ p)[..., None] * d if self.adapt[name] else (x @ d)[..., None] * p)
            return y
        return forward

    def embed(self, t, ids):
        w = t[WORD] if WORD in t else self.E0
        x = F.embedding(ids, w, padding_idx=self.net.config.pad_token_id)
        if self.has_tail:
            residual = (self.Q[ids] @ t['H:A']) @ self.R.T
            x = x + torch.where(ids.eq(self.net.config.pad_token_id)[..., None], residual.detach(), residual)
        return x

    def out(self, t, h):
        w = t[WORD] if WORD in t else self.E0
        bias = t['T:lm_head.bias'] if 'T:lm_head.bias' in t else self.net.lm_head.bias
        logits = F.linear(h, w, bias)
        if self.has_tail:
            logits = logits + ((h @ self.R) @ t['H:A'].T) @ self.Q.T
        return logits

    def logits_targets(self, t, record):
        ids, attention, positions, targets = record
        pad = self.net.config.pad_token_id
        real = (ids != pad).long()
        position_ids = real.cumsum(0) * real + pad
        self.cur = t
        backbone = {k[len('T:roberta.'):]: v for k, v in t.items() if k.startswith('T:roberta.') and k != WORD}
        h = functional_call(self.net.roberta, backbone, (), dict(inputs_embeds=self.embed(t, ids)[None],
                            attention_mask=attention[None], position_ids=position_ids[None]))[0][0]
        head = self.net.lm_head
        dense = {k[len('T:lm_head.dense.'):]: v for k, v in t.items() if k.startswith('T:lm_head.dense.')}
        norm = {k[len('T:lm_head.layer_norm.'):]: v for k, v in t.items() if k.startswith('T:lm_head.layer_norm.')}
        masked = h.index_select(0, positions)
        features = functional_call(head.layer_norm, norm, (F.gelu(functional_call(head.dense, dense, (masked,))),))
        return self.out(t, features), targets

    @staticmethod
    def batch(rows, device):
        return tuple(torch.tensor([r[key] for r in rows], device=device)
                     for key in ('input_ids', 'attention_mask', 'masked_positions', 'targets'))

    @torch.no_grad()
    def grape_refresh(self, _generation):
        for name, layer in self.linears.items():
            u, p = self.theta[f'U:{name}'], self.proj[name]
            layer.weight.add_(u @ p if self.adapt[name] else p @ u)
            u.zero_()
            self.proj[name] = self._projector(layer)
