"""GPT-2-small loading, H32 vocabulary adapter, q/v LoRA and the rank-1 carrier.

Reuses unchanged: dpgrape RandProjectorDP (rank-1, same settings as the RoBERTa
H32 core), TensorProductProjector, shared_vocabulary.projected_embedding /
projected_linear, h32_reference.Carrier.raw_gradient / Adam.
"""
import math, types
import torch
from torch import nn

from settings import ROOT
from h32_reference import Carrier as RobertaCarrier
from projectors import TensorProductProjector
from shared_vocabulary import projected_embedding, projected_linear

MODEL = ROOT / 'materials/models/gpt2'
WORD = 'transformer.wte.weight'
COORDINATES = 'tail_vocabulary_coordinates'
LEFT, RIGHT = 'tail_vocabulary_left_basis', 'tail_vocabulary_right_basis'
CORE_SUFFIXES = ('attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight')


def load(seed, device='cuda:0'):
    from transformers import GPT2LMHeadModel
    torch.manual_seed(int(seed))
    net, info = GPT2LMHeadModel.from_pretrained(str(MODEL), local_files_only=True, torch_dtype=torch.float32,
                                                output_loading_info=True, attn_implementation='eager')
    if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise RuntimeError('GPT-2 state mismatch ' + str(info))
    net = net.to(device); net.config.use_cache = False
    if net.transformer.wte.weight is not net.lm_head.weight or net.lm_head.bias is not None:
        raise RuntimeError('GPT-2 tied vocabulary contract broken')
    return net


def inventory(net):
    c = net.config; h, v, i, l, p = c.n_embd, c.vocab_size, c.n_inner or 4 * c.n_embd, c.n_layer, c.n_positions
    full = l * (4 * h * h + 2 * h * i + 9 * h + i) + v * h + p * h + 2 * h  # tied counted once
    if sum(x.numel() for x in net.parameters()) != full:
        raise RuntimeError('GPT-2 parameter inventory differs')
    r1 = l * (11 * h + 3 * i) + h
    lora = 4 * l * h * 8
    return dict(full=full, vocabulary=v * h, R1_core=r1, R1_H32=r1 + 32, R1_Ew=r1 + v * h, LoRA=lora, LoRA_H32=lora + 32)   # R1_Ew: G12 2026-11-27


def install_h32(net, geometry_dir):
    """E = E0 + Q A R^T at both ends with ONE shared A (same as the RoBERTa adapter)."""
    q = torch.load(geometry_dir / 'public_left_q8.pt', map_location='cpu', weights_only=True)
    r = torch.load(geometry_dir / 'public_right_r4.pt', map_location='cpu', weights_only=True)
    projector = TensorProductProjector(q, r)
    base = net.transformer.wte.weight
    net.register_buffer(LEFT, projector.left_basis.detach().to(base).clone())
    net.register_buffer(RIGHT, projector.right_basis.detach().to(base).clone())
    a = nn.Parameter(torch.zeros(8, 4, device=base.device, dtype=base.dtype))
    net.register_parameter(COORDINATES, a)
    base.requires_grad_(False)
    wte, head = net.transformer.wte, net.lm_head

    def embedding_forward(module, input_ids):
        return projected_embedding(input_ids, module.weight, getattr(net, LEFT), getattr(net, COORDINATES),
                                   getattr(net, RIGHT), padding_idx=module.padding_idx)

    def head_forward(module, hidden):
        return projected_linear(hidden, module.weight, getattr(net, LEFT), getattr(net, COORDINATES),
                                getattr(net, RIGHT), None)
    wte.forward = types.MethodType(embedding_forward, wte)
    head.forward = types.MethodType(head_forward, head)
    return a, projector


class LoRADelta(nn.Module):
    def __init__(self, h, rank, ref):
        super().__init__()
        self.lora_A = nn.Parameter(torch.empty(rank, h, device=ref.device, dtype=ref.dtype))
        self.lora_B = nn.Parameter(torch.zeros(h, rank, device=ref.device, dtype=ref.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return x @ self.lora_A.T @ self.lora_B.T


class QVLoRA(nn.Module):
    """LoRA on the query and value thirds of GPT-2's fused c_attn (Yu et al. 2022: Wq, Wv)."""
    def __init__(self, base, h, rank=8, alpha=16):
        super().__init__()
        self.base, self.h, self.scale = base, h, alpha / rank
        if tuple(base.weight.shape) != (h, 3 * h):
            raise RuntimeError('Unexpected c_attn shape')
        self.q = LoRADelta(h, rank, base.weight); self.v = LoRADelta(h, rank, base.weight)
        for p in base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        out = self.base(x)
        dq, dv = self.q(x) * self.scale, self.v(x) * self.scale
        return out + torch.cat([dq, torch.zeros_like(dq), dv], dim=-1)


def install_lora(net, seed):
    for p in net.parameters():
        p.requires_grad_(False); p.grad = None
    device = next(net.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
        torch.manual_seed(20000 + int(seed))
        for block in net.transformer.h:
            block.attn.c_attn = QVLoRA(block.attn.c_attn, net.config.n_embd)
    return net


class GPT2Carrier(RobertaCarrier):
    """Rank-1 core + all biases (+ optional shared H32 A); other weights frozen.

    Same rules as h32_reference.Carrier._initialize_roberta: projected core
    matrices use RandProjectorDP(rank=1, gaussian, fixed_reference 16), seed
    stream 10000+seed; biases keep every coordinate; LayerNorm weights and
    position embeddings are frozen. raw_gradient/clip/check_frozen are inherited.
    """
    def __init__(self, model, seed, arm, *, tail_scale, geometry_dir=None, loss_fn=None):
        from dpgrape.rand_projector_dp import RandProjectorDP
        if arm not in ('F', 'H32', 'Ew'):   # Ew: G12 2026-11-27, the whole tied embedding matrix as the tail group
            raise ValueError(arm)
        self.loss_fn, self.arm, self.tail_scale, self.dynamic_inventory = loss_fn, arm, float(tail_scale), True
        self.model = model; self.device = next(model.parameters()).device
        actual = dict(model.named_parameters())
        for p in actual.values():
            p.requires_grad_(False)
        self.blocks, self.projectors, self.projector_seeds, offset = [], {}, {}, 0
        rng = torch.Generator().manual_seed(10000 + int(seed))
        self.implicit_word_info = None
        for name, p in actual.items():
            if name == WORD:
                if arm == 'H32':
                    a, projector = install_h32(model, geometry_dir)
                    self.projectors[WORD] = projector
                    self.blocks.append(dict(name=WORD, parameter=a, tail=True, start=offset, end=offset + 32,
                                            projected=False, shape=(8, 4), actual_parameter_name=COORDINATES,
                                            projection_implemented_in_forward=True))
                    offset += 32
                    self.implicit_word_info = dict(mode='implicit shared two-axis word parameterization (GPT-2)')
                elif arm == 'Ew':
                    p.requires_grad_(True)
                    self.blocks.append(dict(name=WORD, parameter=p, tail=True, start=offset, end=offset + p.numel(),
                                            projected=False, shape=tuple(p.shape)))
                    offset += p.numel()
                continue
            projected = name.endswith(CORE_SUFFIXES)
            if not projected and not name.endswith('.bias'):
                continue
            p.requires_grad_(True)
            shape = (max(p.shape), 1) if projected else tuple(p.shape)
            size = math.prod(shape)
            self.blocks.append(dict(name=name, parameter=p, tail=False, start=offset, end=offset + size,
                                    projected=projected, shape=shape))
            offset += size
            if projected:
                obj = RandProjectorDP(rank=1, rand_type='gaussian', scale=1., proj_type='std', nested=True,
                                      max_rank=24, projection_scale_mode='fixed_reference', projection_reference_rank=16)
                obj.update_seed(generator=rng); obj.generate(p.shape, p.dtype, p.device)
                self.projectors[name], self.projector_seeds[name] = obj, int(obj.seed)
        self.tail_mask = torch.zeros(offset, dtype=torch.bool, device=self.device)
        for b in self.blocks:
            if b['tail']:
                self.tail_mask[b['start']:b['end']] = True
        self.active_blocks = [b for b in self.blocks if b['parameter'].requires_grad]
        self.active = [b['parameter'] for b in self.active_blocks]
        c = model.config; inner = c.n_inner or 4 * c.n_embd
        self.expected_core_coordinates = c.n_layer * (11 * c.n_embd + 3 * inner) + c.n_embd
        if int((~self.tail_mask).sum()) != self.expected_core_coordinates:
            raise RuntimeError('GPT-2 rank-1 core inventory differs')
        self.frozen_versions = {n: p._version for n, p in model.named_parameters() if not p.requires_grad}
        self.frozen_versions.update({n: b._version for n, b in model.named_buffers()})
        if len(self.active) != len(self.blocks) or len({id(p) for p in self.active}) != len(self.active):
            raise RuntimeError('Duplicate/frozen carrier parameter')

    def check_frozen(self):
        current = dict(self.model.named_parameters()); current.update(dict(self.model.named_buffers()))
        if any(current[n]._version != v for n, v in self.frozen_versions.items()):
            raise RuntimeError('Frozen GPT-2 parameter or buffer modified')

    def refresh_frozen_versions(self):
        current = dict(self.model.named_parameters()); current.update(dict(self.model.named_buffers()))
        self.frozen_versions = {n: current[n]._version for n in self.frozen_versions}
