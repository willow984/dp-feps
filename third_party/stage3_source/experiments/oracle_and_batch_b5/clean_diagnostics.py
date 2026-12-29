"""Clean (pre-noise) diagnostics allowed in phase D -- document section 4.4.

Persistence whitelist enforced here: scalar norms, singular-value spectra, energy
capture ratios and subspace overlap numbers.  Blacklist: clean gradient vectors,
per-sample gradients, pre-noise carrier coordinate vectors.  Nothing in this module
returns or stores a clean vector.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import torch


def project_into_carrier(clean_frame: torch.Tensor, union_basis: torch.Tensor,
                         top_k: int) -> torch.Tensor:
    """Orthonormal (rank, k) frame: the clean top-k directions seen from the carrier.

    ``clean_frame`` is (carrier_dimension, k) orthonormal in physical space,
    ``union_basis`` is (carrier_dimension, rank) orthonormal.  A detector confined to
    the carrier can never do better than this projection, so it is the correct target.
    """
    coordinates = union_basis.detach().double().t() @ clean_frame.detach().double()[:, :top_k]
    frame, _ = torch.linalg.qr(coordinates, mode="reduced")
    if frame.shape[1] < top_k:
        raise RuntimeError(
            f"B5 clean reference collapsed to rank {frame.shape[1]} inside the carrier"
        )
    return frame[:, :top_k].contiguous()


def frame_overlap(detected: torch.Tensor, reference: torch.Tensor) -> float:
    """||A^T B||_F^2 / k for two orthonormal k-frames in the same space."""
    a = detected.detach().double()
    b = reference.detach().double()
    if a.shape[1] != b.shape[1]:
        raise ValueError("B5 frame overlap needs matching k")
    return float(torch.sum((a.t() @ b) ** 2) / a.shape[1])


def observed_overlap(corrected_list, clean_frames: Sequence[torch.Tensor],
                     top_k: int) -> Dict[str, object]:
    """Mean overlap between the detected top-k corrected directions and the clean top-k."""
    per_object = []
    references = []
    for corrected, clean_frame in zip(corrected_list, clean_frames):
        reference = project_into_carrier(clean_frame, corrected.union_basis, top_k)
        detected = corrected.coordinate_vectors.detach().double()[:, :top_k]
        per_object.append(frame_overlap(detected, reference))
        references.append(reference)
    return {
        "mean_overlap": float(sum(per_object) / len(per_object)),
        "per_object": per_object,
        "references": references,
    }


def random_overlap_null(references: Sequence[torch.Tensor], *, rank: int, top_k: int,
                        draws: int, seed: int, device: str = "cpu") -> torch.Tensor:
    """Null distribution of the 72-object MEAN overlap for uniformly random k-frames.

    Our observed statistic is the mean over objects, so the null must be the mean over
    objects of independent random frames -- not the per-object null, which is far wider.
    Expectation is k / rank.
    """
    generator = torch.Generator(device=device).manual_seed(int(seed))
    objects = len(references)
    stacked = torch.stack([reference.to(device).double() for reference in references])  # (o, rank, k)
    values = torch.randn(int(draws), objects, int(rank), int(top_k),
                         generator=generator, device=device, dtype=torch.float64)
    frames, _ = torch.linalg.qr(values, mode="reduced")            # (draws, o, rank, k)
    products = frames.transpose(-1, -2) @ stacked.unsqueeze(0)     # (draws, o, k, k)
    per_object = torch.sum(products ** 2, dim=(-1, -2)) / float(top_k)
    return per_object.mean(dim=1)                                   # (draws,)


def clean_scalar_record(raw: Dict[str, object]) -> Dict[str, object]:
    """Normalise one optimizer clean-scalar capture into a flat, vector-free record."""
    per_object = [float(value) for value in raw["per_object_clean_norm"]]
    return {
        "step": int(raw["optimizer_step"]),
        "divisor": float(raw["divisor"]),
        "global_clean_norm": float(raw["global_clean_norm"]),
        "global_projected_clean_norm": float(raw["global_projected_clean_norm"]),
        "per_object_clean_norm": per_object,
        "objects": len(per_object),
        "contains_vector": False,
    }


def snr_summary(clean_records: Sequence[Dict[str, object]], *, nu: float, rank: int,
                total_nonrank: int) -> Dict[str, float]:
    """Measured clean-signal vs noise magnitude in the carrier (document section 10.7)."""
    if not clean_records:
        return {}
    projected = [record["global_projected_clean_norm"] for record in clean_records]
    mean_signal = sum(projected) / len(projected)
    coordinates = int(rank) * int(total_nonrank)
    expected_noise_norm = float(nu) * math.sqrt(coordinates)
    return {
        "steps": len(clean_records),
        "coordinate_noise_std_nu": float(nu),
        "carrier_coordinates": coordinates,
        "measured_clean_projected_norm_mean": mean_signal,
        "measured_clean_projected_norm_min": min(projected),
        "measured_clean_projected_norm_max": max(projected),
        "expected_noise_norm": expected_noise_norm,
        "measured_snr": mean_signal / expected_noise_norm if expected_noise_norm else 0.0,
    }
