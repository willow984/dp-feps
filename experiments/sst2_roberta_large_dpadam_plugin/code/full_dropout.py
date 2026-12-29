"""Record-local dropout: batching/order/padding cannot alter another record's masked query.

These public deterministic masks are not DP noise. Secure sampling and Gaussian streams are unchanged.
SplitMix64 maps (run seed, step, module, record ID, tensor coordinate) to Bernoulli masks.
"""
import hashlib
import torch
from torch import nn


def signed(value):
    return value if value < 2**63 else value - 2**64


def logical_right(value, shift):
    return (value >> shift) & ((1 << (64 - shift)) - 1)


class Context:
    def __init__(self, seed, device):
        self.seed, self.device = seed, device
        self.keys = None
        self.step = 0
        self.cache = {}

    def set(self, records, step):
        keys = []
        for row in records:
            name = str(row['id'])
            if name not in self.cache:
                self.cache[name] = signed(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little'))
            keys.append(self.cache[name])
        self.keys = torch.tensor(keys, device=self.device, dtype=torch.int64)
        self.step = step


class RecordDropout(nn.Module):
    def __init__(self, p, context, module_index):
        super().__init__()
        self.p, self.context, self.module_index = float(p), context, module_index

    def forward(self, value):
        if not self.training or self.p == 0:
            return value
        ctx = self.context
        if ctx.keys is None or len(ctx.keys) != value.shape[0]:
            raise RuntimeError('Dropout record identity not set')
        if value.ndim == 3:
            length, width = value.shape[1:]
            coordinate = torch.arange(length * width, device=value.device).reshape(1, length, width)
        elif value.ndim == 4:
            heads, first, second = value.shape[1:]
            coordinate = (torch.arange(heads, device=value.device)[:, None, None] * 128 * 128
                + torch.arange(first, device=value.device)[None, :, None] * 128
                + torch.arange(second, device=value.device)[None, None, :])[None]
        else:
            raise ValueError('Undeclared RoBERTa dropout shape')
        offset = (ctx.seed * 1000000007 + ctx.step * 1000003 + self.module_index * 10007) % 2**63
        key = ctx.keys.reshape((-1,) + (1,) * (value.ndim - 1))
        z = key + coordinate + offset + signed(0x9E3779B97F4A7C15)
        z = (z ^ logical_right(z, 30)) * signed(0xBF58476D1CE4E5B9)
        z = (z ^ logical_right(z, 27)) * signed(0x94D049BB133111EB)
        z = z ^ logical_right(z, 31)
        uniform = logical_right(z, 40)
        keep = uniform >= int(self.p * 2**24)
        return value * keep.to(value.dtype) / (1 - self.p)


def install(net, seed):
    context = Context(seed, next(net.parameters()).device)
    modules = dict(net.named_modules())
    names = [n for n, m in modules.items() if isinstance(m, nn.Dropout)]
    for index, name in enumerate(names):
        parent, _, leaf = name.rpartition('.')
        previous = modules[name]
        if previous.inplace:
            raise ValueError('Inplace dropout is not supported')
        modules[parent]._modules[leaf] = RecordDropout(previous.p, context, index)
    if len(names) != 3 * net.config.num_hidden_layers + 1:   # 2026-11-19: 37 for RoBERTa-base, 73 for RoBERTa-large
        raise RuntimeError('RoBERTa dropout inventory changed')
    return context

