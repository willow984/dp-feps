"""BERT-base-uncased support for the H32/Hk complete scheme on PubMed MLM (phase 21).

Same rules as h32_reference.Carrier._initialize_roberta:
  - the 72 encoder Linear weights are rank-1 Gaussian-projected (RandProjectorDP, stream 10000+seed);
  - every bias is active (incl. the tied output bias cls.predictions.bias);
  - position / token-type embeddings, MLM transform dense weight and all LayerNorm weights are frozen;
  - the tied word embedding / decoder weight is frozen (F) or replaced by E0 + Q A R^T (Hk).
raw_gradient / check_frozen / refresh_frozen_versions / manifest are inherited unchanged.
"""
import hashlib, json, math, types
from pathlib import Path

import torch
from torch.nn import functional as F

from settings import ROOT, read_json
from h32_reference import Carrier as ReferenceCarrier
from projectors import TensorProductProjector
from shared_vocabulary import projected_embedding, projected_linear

MODEL = ROOT / 'materials/models/bert-base-uncased'
WORD = 'bert.embeddings.word_embeddings.weight'
POSITION = 'bert.embeddings.position_embeddings.weight'
TRANSFORM = 'cls.predictions.transform.dense.weight'
OMITTED = {POSITION, TRANSFORM}
COORDINATES = 'tail_vocabulary_coordinates'
LEFT, RIGHT = 'tail_vocabulary_left_basis', 'tail_vocabulary_right_basis'
ALLOWED_UNUSED = {'bert.pooler.dense.bias', 'bert.pooler.dense.weight', 'cls.seq_relationship.bias', 'cls.seq_relationship.weight'}
MASK_ID, VOCAB, TARGETS, LENGTH = 103, 30522, 19, 128
HISTORICAL = dict(physical=109514298, F=244794, H32=244826, H32_scale=0.010448280316629529)


def load(seed, device='cuda:0'):
    from transformers import BertForMaskedLM
    torch.manual_seed(int(seed))
    net, info = BertForMaskedLM.from_pretrained(str(MODEL), local_files_only=True, torch_dtype=torch.float32,
                                                output_loading_info=True, attn_implementation='eager')
    if info['missing_keys'] or info['mismatched_keys'] or info['error_msgs'] or set(info['unexpected_keys']) - ALLOWED_UNUSED:
        raise RuntimeError('BERT MLM state mismatch: ' + str(info))
    net = net.to(device)
    if net.bert.embeddings.word_embeddings.weight is not net.cls.predictions.decoder.weight \
            or net.cls.predictions.bias is not net.cls.predictions.decoder.bias:
        raise RuntimeError('BERT tied vocabulary / output bias contract broken')
    if sum(p.numel() for p in net.parameters()) != HISTORICAL['physical']:
        raise RuntimeError('BERT physical parameter count differs from the T4 history')
    return net


# ---------------------------------------------------------------- data and objective
def relative_data(split):
    return f'data/bert-base-uncased/{split}.json'


def validate(r):
    ids, pos, tg = r['input_ids'], r['masked_positions'], r['targets']
    if len(ids) != LENGTH or len(r['attention_mask']) != LENGTH or len(pos) != TARGETS or len(tg) != TARGETS:
        raise ValueError('BERT PubMed record shape')
    if any(ids[p] != MASK_ID for p in pos) or any(not 0 <= t < VOCAB for t in tg) or ids[0] != 101:
        raise ValueError('BERT PubMed record contract')
    return r


def data(split):
    rel = relative_data(split)
    expected = read_json(ROOT / 'data/common_manifest.json')['files'][rel]['sha256']
    if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
        raise RuntimeError('BERT data changed ' + rel)
    rows = read_json(ROOT / rel)
    for r in rows:
        validate(r)
    return rows


def record_logits(net, record):
    device = next(net.parameters()).device
    ids = torch.tensor([record['input_ids']], device=device)
    attn = torch.tensor([record['attention_mask']], device=device)
    hidden = net.bert(input_ids=ids, attention_mask=attn)[0]
    logits = net.cls(hidden[:, record['masked_positions'], :]).squeeze(0)
    targets = torch.tensor(record['targets'], device=device)
    if logits.shape != (TARGETS, VOCAB):
        raise RuntimeError('Unexpected BERT MLM output shape')
    return logits, targets


def loss_fn(net, record):
    logits, targets = record_logits(net, record)
    return F.cross_entropy(logits, targets, reduction='mean')


def logits(net, record, task=None):
    return record_logits(net, record)[0]


@torch.no_grad()
def evaluate(net, rows, task=None, path=None):
    """All 19 targets per abstract (same 'all' slot as scoring.evaluate)."""
    was = net.training; net.eval(); loss_sum = 0.; correct = tokens = 0
    handle = None if path is None else Path(path).open('x')
    try:
        for r in rows:
            lg, t = record_logits(net, r)
            loss = F.cross_entropy(lg, t, reduction='none').double()
            if not torch.isfinite(loss).all():
                raise RuntimeError('Nonfinite endpoint')
            pred = lg.argmax(-1)
            loss_sum += float(loss.sum()); correct += int((pred == t).sum()); tokens += t.numel()
            if handle:
                handle.write(json.dumps(dict(id=r['id'], targets=t.tolist(), predictions=pred.tolist(),
                                             token_losses=loss.tolist())) + '\n')
    finally:
        if handle:
            handle.close()
        net.train(was)
    return dict(all=dict(document_mean_loss=loss_sum / tokens, token_weighted_loss=loss_sum / tokens,
                         token_accuracy=correct / tokens, documents=len(rows), masked_tokens=tokens, correct_tokens=correct))


# ---------------------------------------------------------------- vocabulary adapter
def install_vocabulary(net, q, r):
    projector = TensorProductProjector(q, r)
    emb, dec = net.bert.embeddings.word_embeddings, net.cls.predictions.decoder
    base = emb.weight
    if base is not dec.weight or net.cls.predictions.bias is not dec.bias:
        raise RuntimeError('BERT tied vocabulary broken')
    net.register_buffer(LEFT, projector.left_basis.detach().to(base).clone())
    net.register_buffer(RIGHT, projector.right_basis.detach().to(base).clone())
    a = torch.nn.Parameter(torch.zeros(q.shape[1], r.shape[1], device=base.device, dtype=base.dtype))
    net.register_parameter(COORDINATES, a)
    base.requires_grad_(False)

    def embedding_forward(module, input_ids):
        return projected_embedding(input_ids, module.weight, getattr(net, LEFT), getattr(net, COORDINATES),
                                   getattr(net, RIGHT), padding_idx=module.padding_idx)

    def decoder_forward(module, hidden):
        return projected_linear(hidden, module.weight, getattr(net, LEFT), getattr(net, COORDINATES),
                                getattr(net, RIGHT), module.bias)
    emb.forward = types.MethodType(embedding_forward, emb)
    dec.forward = types.MethodType(decoder_forward, dec)
    return a, projector


class BertRankCarrier(ReferenceCarrier):
    def __init__(self, model, seed, arm, *, k, r, tail_scale, geometry_dir, q_file, r_file, loss_fn):
        from dpgrape.rand_projector_dp import RandProjectorDP
        if arm not in ('F', 'H32'):
            raise ValueError(arm)
        self.loss_fn, self.arm, self.tail_scale, self.dynamic_inventory = loss_fn, arm, float(tail_scale), True
        if arm != 'F' and (not math.isfinite(self.tail_scale) or self.tail_scale <= 0):
            raise ValueError('A fixed positive public tail scale is required')
        self.model = model; self.device = next(model.parameters()).device
        c = model.config; h, v, inner, layers = c.hidden_size, c.vocab_size, c.intermediate_size, c.num_hidden_layers
        actual = dict(model.named_parameters())
        core = []
        for l in range(layers):
            p = f'bert.encoder.layer.{l}.'
            core += [p + s + '.weight' for s in ('attention.self.query', 'attention.self.key', 'attention.self.value',
                                                 'attention.output.dense', 'intermediate.dense', 'output.dense')]
        projected_names = core + [WORD, POSITION, TRANSFORM]   # same order rule as the RoBERTa inventory
        for p in actual.values():
            p.requires_grad_(False)
        self.blocks, offset = [], 0
        for name, p in actual.items():
            projected = name in projected_names
            if not projected and not name.endswith('.bias'):
                continue
            if name in OMITTED or (name == WORD and arm == 'F'):
                continue
            if name == WORD:
                continue  # added below as the implicit (k, r) block
            p.requires_grad_(True)
            shape = (max(p.shape), 1) if projected else tuple(p.shape)
            size = math.prod(shape)
            self.blocks.append(dict(name=name, parameter=p, tail=False, start=offset, end=offset + size,
                                    projected=projected, shape=shape))
            offset += size
        self.expected_core_coordinates = layers * (11 * h + 3 * inner) + 3 * h + v
        if offset != self.expected_core_coordinates:
            raise RuntimeError(f'BERT core inventory {offset} != {self.expected_core_coordinates}')
        self.projectors, self.projector_seeds = {}, {}
        rng = torch.Generator().manual_seed(10000 + int(seed))
        for name in projected_names:
            p = actual[name]
            obj = RandProjectorDP(rank=1, rand_type='gaussian', scale=1., proj_type='std', nested=True, max_rank=24,
                                  projection_scale_mode='fixed_reference', projection_reference_rank=16)
            obj.update_seed(generator=rng); obj.generate(p.shape, p.dtype, p.device)
            self.projectors[name], self.projector_seeds[name] = obj, int(obj.seed)
        self.implicit_word_info = None
        if arm == 'H32':
            q = torch.load(Path(geometry_dir) / q_file, map_location='cpu', weights_only=True)[:, :k].contiguous()
            rr = torch.load(Path(geometry_dir) / r_file, map_location='cpu', weights_only=True)[:, :r].contiguous()
            a, projector = install_vocabulary(model, q, rr)
            self.projectors[WORD] = projector
            self.blocks.append(dict(name=WORD, parameter=a, tail=True, start=offset, end=offset + k * r, projected=False,
                                    shape=(k, r), actual_parameter_name=COORDINATES, projection_implemented_in_forward=True))
            offset += k * r
            self.implicit_word_info = dict(mode='implicit shared two-axis word parameterization (BERT)', k=k, r=r)
        self.tail_mask = torch.zeros(offset, dtype=torch.bool, device=self.device)
        for b in self.blocks:
            if b['tail']:
                self.tail_mask[b['start']:b['end']] = True
        self.active_blocks = [b for b in self.blocks if b['parameter'].requires_grad]
        self.active = [b['parameter'] for b in self.active_blocks]
        if len(self.active) != len(self.blocks) or len({id(p) for p in self.active}) != len(self.active):
            raise RuntimeError('Duplicate or frozen optimizer parameter')
        self.frozen_versions = {n: p._version for n, p in model.named_parameters() if not p.requires_grad}
        self.check_frozen()
