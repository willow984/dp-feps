"""Order-independent Gaussian streams for paired mechanism comparisons."""

from __future__ import annotations

import hashlib

import torch


def _payload(base_seed: int, step: int, canonical_name: str, domain: str) -> bytes:
    return f"s3e3-v1|{int(base_seed)}|{int(step)}|{canonical_name}|{domain}".encode("utf-8")


def noise_key_digest(base_seed: int, step: int, canonical_name: str, domain: str) -> str:
    return hashlib.sha256(_payload(base_seed, step, canonical_name, domain)).hexdigest()


def _seed(base_seed: int, step: int, canonical_name: str, domain: str) -> int:
    raw = hashlib.sha256(_payload(base_seed, step, canonical_name, domain)).digest()
    # torch.Generator.manual_seed accepts a signed 64-bit-compatible positive value.
    return int.from_bytes(raw[:8], "little") % (2**63 - 1)


def keyed_gaussian(
    reference: torch.Tensor,
    *,
    std: float,
    base_seed: int,
    step: int,
    canonical_name: str,
    domain: str,
) -> torch.Tensor:
    if float(std) < 0:
        raise ValueError("Gaussian standard deviation must be non-negative")
    generator = torch.Generator(device=reference.device)
    generator.manual_seed(_seed(base_seed, step, canonical_name, domain))
    return torch.normal(
        mean=0.0,
        std=float(std),
        size=reference.shape,
        generator=generator,
        device=reference.device,
        dtype=reference.dtype,
    )
