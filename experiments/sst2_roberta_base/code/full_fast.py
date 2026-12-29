"""Batched per-record SST-2 gradients; audited engines still clip/noise/update in their own coordinates."""
import json
import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import gelu
from dp_lora import LoRALinear
from implicit_carrier_adapter import WORD, COORDINATES, LEFT, RIGHT
from phase16_spec import grouped
from fast_gpu import buckets
from full_dropout import install as install_dropout

VB = 'lm_head.bias'


class Fast:
    def __init__(self, eng):
        self.eng, self.net = eng, eng.model
        self.device = eng.device
        self.h32 = eng.method.endswith('H32')
        self.dense_word = eng.method == 'G-Ew'
        self.dropout = install_dropout(self.net, eng.row['seed'])
        self.tape = None
        self.mods = dict(self.net.named_modules())
        self.owners, self.layout = {}, []
        self.word_index = None
        offset = 0
        for i, block in enumerate(eng.engine.blocks):
            name = block['name']
            if name == WORD:
                self.word_index = i
                continue
            a, b = offset, offset + block['numel']
            self.layout.append((i, block, a, b))
            offset = b
            if name == VB:
                self.bias_slice = (a, b)
                continue
            owner, _, leaf = name.rpartition('.')
            mod = self.mods[owner]
            if not isinstance(mod, (nn.Linear, nn.LayerNorm, nn.Embedding, LoRALinear)):
                raise ValueError('Uncovered parameter owner: ' + name)
            self.owners.setdefault(owner, {})[leaf] = (block, a, b)
        self.core_size = offset
        self.size = offset + (32 if self.h32 else 0)
        if self.core_size != eng.core_coordinates:
            raise RuntimeError('Batched core inventory differs from DP inventory')
        for owner in self.owners:
            self.mods[owner].register_forward_hook(self.capture(owner))
        if self.h32 or self.dense_word:
            self.net.roberta.embeddings.word_embeddings.register_forward_hook(self.capture('::word'))
        if self.dense_word != (self.word_index is not None):
            raise RuntimeError('Dense vocabulary routing mismatch')

    def capture(self, owner):
        def hook(module, inp, out):
            if self.tape is not None:
                if not out.requires_grad:
                    raise RuntimeError('Protected module detached: ' + owner)
                self.tape[owner] = (inp[0], out)
        return hook

    def forward(self, recs):
        if self.net.training:
            self.dropout.set(recs, self.eng.logical_step)
        ids = torch.tensor([r['input_ids'] for r in recs], device=self.device)
        mask = torch.tensor([r['attention_mask'] for r in recs], device=self.device)
        length = int(mask.sum(1).max())
        if not bool((mask[:, :length].sum(1) == mask.sum(1)).all()):
            raise ValueError('Noncontiguous attention mask')
        ids, mask = ids[:, :length], mask[:, :length]
        hidden = self.net.roberta(input_ids=ids, attention_mask=mask)[0]
        pos = torch.tensor([r['mask_position'] for r in recs], device=self.device)
        z = hidden[torch.arange(len(recs), device=self.device), pos][:, None]
        head = self.net.lm_head.layer_norm(gelu(self.net.lm_head.dense(z)))[:, 0]
        vids = torch.tensor(recs[0]['verbalizer_ids'], device=self.device)
        if any(r['verbalizer_ids'] != recs[0]['verbalizer_ids'] for r in recs):
            raise ValueError('Verbalizer changed within batch')
        weight = self.net.roberta.embeddings.word_embeddings.weight
        logits = head @ weight[vids].T + self.net.lm_head.bias[vids]
        if self.h32:
            q, a, rr = getattr(self.net, LEFT), getattr(self.net, COORDINATES), getattr(self.net, RIGHT)
            logits = logits + (head @ rr @ a.T) @ q[vids].T
        labels = torch.tensor([r['label'] for r in recs], device=self.device)
        return F.cross_entropy(logits, labels, reduction='none'), logits, head, ids, vids

    def raw(self, recs):
        count = len(recs)
        self.tape = {}
        loss, logits, head, ids, vids = self.forward(recs)
        tape, self.tape = self.tape, None
        names = list(tape)
        gradients = torch.autograd.grad(loss.sum(), [tape[n][1] for n in names] + [logits])
        delta, dl = dict(zip(names, gradients[:-1])), gradients[-1]
        raw = torch.zeros(count, self.size, device=self.device)
        word = None
        with torch.no_grad():
            for owner, leaves in self.owners.items():
                mod = self.mods[owner]
                x, _ = tape[owner]
                g = delta[owner]
                for leaf, (block, start, end) in leaves.items():
                    if isinstance(mod, LoRALinear):
                        scale = mod.alpha / mod.rank
                        if leaf == 'lora_A':
                            value = torch.einsum('btr,btn->brn', g @ mod.lora_B, x) * scale
                        elif leaf == 'lora_B':
                            value = torch.einsum('btm,btr->bmr', g, x @ mod.lora_A.T) * scale
                        else:
                            raise ValueError('Unknown LoRA parameter: ' + leaf)
                    elif leaf == 'bias':
                        value = g.sum(1)
                    elif isinstance(mod, nn.Embedding):
                        value = torch.zeros((count,) + tuple(mod.weight.shape), device=self.device)
                        if mod.padding_idx is not None:
                            g = g * x.ne(mod.padding_idx).unsqueeze(-1)
                        value.scatter_add_(1, x[:, :, None].expand_as(g), g)
                    elif isinstance(mod, nn.LayerNorm):
                        normed = F.layer_norm(x, mod.normalized_shape, None, None, mod.eps)
                        value = (g * normed).sum(1)
                    elif block['projected']:
                        projection = block['projection']
                        if block['projection_axis'] == 'right':
                            value = torch.einsum('btm,btr->bmr', g, x @ projection.T)
                        else:
                            value = torch.einsum('btr,btn->brn', g @ projection, x)
                    else:
                        value = torch.einsum('btm,btn->bmn', g, x)
                    raw[:, start:end] = value.reshape(count, -1)
            if self.eng.method.startswith('G-'):
                raw[:, self.bias_slice[0] + vids] = dl
            if self.h32:
                q, rr = getattr(self.net, LEFT), getattr(self.net, RIGHT)
                keep = ids.ne(self.net.roberta.embeddings.word_embeddings.padding_idx).unsqueeze(-1)
                gin = torch.einsum('btk,btr->bkr', F.embedding(ids, q) * keep, delta['::word'] @ rr)
                gout = torch.einsum('bk,br->bkr', dl @ q[vids], head @ rr)
                raw[:, self.core_size:] = (gin + gout).reshape(count, 32)
            if self.dense_word:
                keep = ids.ne(self.net.roberta.embeddings.word_embeddings.padding_idx).unsqueeze(-1)
                values = torch.cat((delta['::word'] * keep, dl[:, :, None] * head[:, None, :]), dim=1).double()
                word = (torch.cat((ids, vids.expand(count, -1)), dim=1), values)
        return raw, word, loss.detach()

    @staticmethod
    def word_squared(word):
        ids, values = word
        gram = values @ values.transpose(1, 2)
        return (gram * ids[:, :, None].eq(ids[:, None, :])).sum((1, 2)).clamp_min(0)

    def clip(self, raw, word):
        value = raw.double()
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError('Nonfinite per-record query')
        core = value[:, :self.core_size]
        if self.h32:
            # Same inward FP64 margin as Claude's batched path; C and both group caps are unchanged.
            margin = 1 - 1e-12
            cap = self.eng.CC
            norm = core.norm(dim=1)
            value[:, :self.core_size] = core * torch.clamp(cap * margin / norm.clamp_min(1e-300), max=1.)[:, None]
            tail = value[:, self.core_size:] * self.eng.row['tail_scale']
            tn = tail.norm(dim=1)
            value[:, self.core_size:] = tail * torch.clamp(self.eng.CT * margin / tn.clamp_min(1e-300), max=1.)[:, None]
            joint = value.norm(dim=1)
            coefficient = None
        else:
            squared = core.square().sum(1)
            if self.dense_word:
                squared = squared + self.word_squared(word)
            norm = squared.sqrt()
            margin = 1 - 8 * torch.finfo(torch.float32).eps
            coefficient = torch.clamp(self.eng.C * margin / norm.clamp_min(1e-300), max=1.)
            value *= coefficient[:, None]
            joint = norm * coefficient
        if not bool(torch.isfinite(joint).all()) or bool((joint > self.eng.C).any()):
            raise RuntimeError('Per-record sensitivity bound violated')
        return value, coefficient, joint

    @torch.no_grad()
    def add_query(self, query, word, coefficient):
        for i, block, start, end in self.layout:
            self.eng.engine.sums[i].add_(query[:, start:end].sum(0).view(block['shape']))
        if self.h32:
            self.eng.tail_sum.add_(query[:, self.core_size:].sum(0))
        if self.dense_word:
            ids, values = word
            self.eng.engine.sums[self.word_index].index_add_(0, ids.reshape(-1),
                (values * coefficient[:, None, None]).reshape(-1, values.shape[-1]))
        self.eng.engine.record_count += len(query)

    def accumulate(self, recs, seed):
        for j, idx in enumerate(buckets(recs, budget=self.eng.row['batch_token_budget'], cap=self.eng.row['batch_cap'])):
            torch.manual_seed(int(seed) + j)
            raw, word, _ = self.raw([recs[i] for i in idx])
            query, coefficient, _ = self.clip(raw, word)
            self.add_query(query, word, coefficient)

    def step(self, recs, streams, seed):
        self.net.train()
        self.eng.begin_step()
        self.accumulate(recs, seed)
        return self.eng.finish_step(streams)

    @torch.no_grad()
    def evaluate(self, recs, path=None):
        training = self.net.training
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(self.device)
        self.net.eval()
        result = [None] * len(recs)
        for idx in buckets(recs, budget=6000, cap=128):
            loss, logits, _, _, _ = self.forward([recs[i] for i in idx])
            for j, i in enumerate(idx):
                result[i] = dict(id=recs[i]['id'], label=recs[i]['label'],
                    prediction=int(logits[j].argmax()), label_logits=logits[j].double().tolist(),
                    probabilities=logits[j].softmax(-1).double().tolist(), loss=float(loss[j]))
        self.net.train(training)
        if not torch.equal(cpu_rng, torch.get_rng_state()) or not torch.equal(cuda_rng, torch.cuda.get_rng_state(self.device)):
            raise RuntimeError('Evaluation consumed a training random stream')
        if path is not None:
            with open(path, 'x') as handle:
                for row in result:
                    handle.write(json.dumps(row) + '\n')
        return dict(records=len(result), accuracy=sum(r['prediction'] == r['label'] for r in result) / len(result),
                    loss=sum(r['loss'] for r in result) / len(result))
