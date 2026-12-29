from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict

import torch

from experiments.private_adam_basis_b4.factors import CompressedUpdate
from experiments.private_adam_basis_b41.exact_factors import exact_factorize, factor_bytes


@dataclass
class PreadamSnapshot:
    factor: CompressedUpdate
    carrier_basis: torch.Tensor
    nonrank_dimension: int
    noise_std: float
    mapping_scale: float
    source: str

    @property
    def bytes(self):
        return factor_bytes(self.factor) + self.carrier_basis.numel() * self.carrier_basis.element_size()

    def cpu_payload(self):
        return {
            "factor": self.factor.cpu_payload(),
            "carrier_basis": self.carrier_basis.cpu(),
            "nonrank_dimension": self.nonrank_dimension,
            "noise_std": self.noise_std,
            "mapping_scale": self.mapping_scale,
            "source": self.source,
        }


def _factor_from_payload(payload) -> CompressedUpdate:
    return CompressedUpdate(**payload)


def snapshot_from_payload(payload) -> PreadamSnapshot:
    return PreadamSnapshot(
        factor=_factor_from_payload(payload["factor"]),
        carrier_basis=payload["carrier_basis"].float().cpu().contiguous(),
        nonrank_dimension=int(payload["nonrank_dimension"]),
        noise_std=float(payload["noise_std"]),
        mapping_scale=float(payload["mapping_scale"]),
        source=str(payload["source"]),
    )


def make_snapshot(raw: Dict[str, object], relative_tolerance=1e-12) -> PreadamSnapshot:
    if raw.get("source") != "post_noise_pre_adam_optimizer_input":
        raise RuntimeError("B4.2 refuses a snapshot outside post-noise/pre-Adam")
    if raw.get("contains_prenoise_private_value", True):
        raise RuntimeError("B4.2 raw snapshot claims to contain a pre-noise private value")
    item = exact_factorize(raw, relative_tolerance)
    basis = raw["carrier_basis"].detach().float().cpu().contiguous()
    if basis.ndim != 2 or basis.shape[1] != item.original_rank:
        raise RuntimeError("B4.2 carrier-basis rank disagrees with exact factor")
    if not torch.isfinite(basis).all():
        raise RuntimeError("B4.2 carrier basis is non-finite")
    return PreadamSnapshot(
        factor=item,
        carrier_basis=basis,
        nonrank_dimension=int(raw["nonrank_dimension"]),
        noise_std=float(raw["noise_std_after_mean"]),
        mapping_scale=float(raw["mapping_scale"]),
        source=str(raw["source"]),
    )


def tensor_sha(*values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

