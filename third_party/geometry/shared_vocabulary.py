"""A fixed-basis shared vocabulary without a dense vocabulary weight gradient.

This is an implementation of E = E0 + Q A R.T, not a new algorithm. Both
functions must receive the SAME A parameter. E0, Q and R are fixed buffers.
Neither forward materializes Q A R.T or a per-record V-by-d weight gradient.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _check(base_weight, left_basis, coordinates, right_basis):
    v, d = base_weight.shape
    k, r = coordinates.shape
    if left_basis.shape != (v, k) or right_basis.shape != (d, r):
        raise ValueError('Inconsistent E0, Q, A and R shapes')
    if base_weight.requires_grad or left_basis.requires_grad or right_basis.requires_grad:
        raise ValueError('E0, Q and R must be fixed; only A is trainable')
    if any(t.device != coordinates.device or t.dtype != coordinates.dtype
           for t in (base_weight, left_basis, right_basis)):
        raise ValueError('E0, Q, A and R must share dtype and device')


def projected_embedding(input_ids, base_weight, left_basis, coordinates,
                        right_basis, *, padding_idx=None):
    """Embedding lookup with the same forward/backward padding semantics as E.

PyTorch embedding returns its current padding row but suppresses that row's
input-path gradient. Since Q is fixed, padding_idx on lookup(Q) alone would
NOT suppress A's gradient. The detached branch below preserves this detail.
    """
    _check(base_weight, left_basis, coordinates, right_basis)
    original = F.embedding(input_ids, base_weight, padding_idx=padding_idx)
    low = F.embedding(input_ids, left_basis) @ coordinates
    residual = low @ right_basis.T
    if padding_idx is not None:
        pad = padding_idx if padding_idx >= 0 else base_weight.shape[0] + padding_idx
        residual = torch.where(input_ids.eq(pad).unsqueeze(-1), residual.detach(), residual)
    return original + residual


def projected_linear(hidden, base_weight, left_basis, coordinates,
                     right_basis, bias=None):
    """Linear tied decoder; ordinary output bias remains a separate parameter."""
    _check(base_weight, left_basis, coordinates, right_basis)
    original = F.linear(hidden, base_weight, bias)
    residual = ((hidden @ right_basis) @ coordinates.T) @ left_basis.T
    return original + residual


class SharedProjectedVocabulary(nn.Module):
    """Single canonical owner of A; call embedding and linear on this object.

Output bias is deliberately an external argument so the caller can preserve
its existing tied bias aliases and privacy parameter inventory. No decoder
copy of A is registered. Loading a pretrained E0 does not train E0.
    """
    def __init__(self, base_weight, left_basis, right_basis):
        super().__init__()
        for name, value in [('base_weight', base_weight),
                            ('left_basis', left_basis),
                            ('right_basis', right_basis)]:
            self.register_buffer(name, torch.as_tensor(value).detach().clone().contiguous())
        self.coordinates = nn.Parameter(torch.zeros(
            self.left_basis.shape[1], self.right_basis.shape[1],
            dtype=self.base_weight.dtype, device=self.base_weight.device))
        _check(self.base_weight, self.left_basis, self.coordinates, self.right_basis)

    def embedding(self, input_ids, *, padding_idx=None):
        return projected_embedding(input_ids, self.base_weight, self.left_basis,
                                   self.coordinates, self.right_basis, padding_idx=padding_idx)

    def linear(self, hidden, bias=None):
        return projected_linear(hidden, self.base_weight, self.left_basis,
                                self.coordinates, self.right_basis, bias)
