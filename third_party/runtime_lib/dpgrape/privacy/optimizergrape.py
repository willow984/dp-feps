# This file implements a flat-clipping optimizer for DP-GRAPE, based on opacus.optimizers.optimizer.py

from __future__ import annotations

from typing import Optional

import torch
from torch.optim import Optimizer

from opacus.optimizers import DPOptimizer
from opacus.optimizers.optimizer import _check_processed_flag, _mark_as_processed, _generate_noise

from ..rand_projector_dp import RandProjectorDP


class DPOptimizerRandomProj(DPOptimizer):

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        noise_multiplier: float,
        max_grad_norm: float,
        expected_batch_size: Optional[int],
        loss_reduction: str = "mean",
        generator=None,
        secure_mode: bool = False,
    ):
        super().__init__(
            optimizer,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            expected_batch_size=expected_batch_size,
            loss_reduction=loss_reduction,
            generator=generator,
            secure_mode=secure_mode,
        )
        # New for Rand Projection
        for p in self.params:
            # For DP-random projection, need a place to store accumulated projected gradients
            p.proj_grad = None
        self.privacy_microbatch_index = 0
        self.last_privacy_trace_event = None
        self.noise_injection_count = 0
        self._diagnostic_norm_chunks = []
        self._diagnostic_clip_factor_chunks = []
        self._pending_mechanism_diagnostics = None

    def clip_and_accumulate(self):
        """Opacus flat clipping with read-only mechanism statistics."""
        if len(self.grad_samples[0]) == 0:
            per_sample_norms = torch.zeros((0,), device=self.params[0].device)
            per_sample_clip_factor = torch.zeros_like(per_sample_norms)
        else:
            per_param_norms = [
                grad.reshape(len(grad), -1).norm(2, dim=-1)
                for grad in self.grad_samples
            ]
            per_sample_norms = torch.stack(per_param_norms, dim=1).norm(2, dim=1)
            per_sample_clip_factor = (
                self.max_grad_norm / (per_sample_norms + 1e-6)
            ).clamp(max=1.0)
        self._diagnostic_norm_chunks.append(per_sample_norms.detach())
        self._diagnostic_clip_factor_chunks.append(per_sample_clip_factor.detach())

        for parameter in self.params:
            _check_processed_flag(parameter.grad_sample)
            grad_sample = self._get_flat_grad_sample(parameter)
            grad = torch.einsum("i,i...->...", per_sample_clip_factor, grad_sample)
            if parameter.summed_grad is not None:
                parameter.summed_grad += grad
            else:
                parameter.summed_grad = grad
            _mark_as_processed(parameter.grad_sample)


    def add_noise(self):
        """
        Add noise to clipped gradients, divide by batch size
        put result in p.proj_grad for galore params or p.grad for non-galore params
        Args:
            None
        Returns:
            None
        """
        self.noise_injection_count += 1
        clean_aggregate_sq = 0.0
        sampled_noise_sq = 0.0
        for group in self.original_optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    _check_processed_flag(p.summed_grad) 
                    state = self.original_optimizer.state[p]
                    noise = _generate_noise(
                        std=self.noise_multiplier * self.max_grad_norm,
                        reference=p.summed_grad,  
                        generator=self.generator,
                        secure_mode=self.secure_mode,
                    )
                    clean_aggregate_sq += float(
                        torch.sum(p.summed_grad.detach().float() ** 2).item()
                    )
                    sampled_noise_sq += float(torch.sum(noise.detach().float() ** 2).item())

                    # New for Rand Projection
                    if "rank" in group and "projector" in state:  # GaLore params
                        p.proj_grad = p.summed_grad + noise  # Need additional proj_grad field beacuse it is a different shape than grad
                    else:
                        p.grad = p.summed_grad + noise
                        
                    _mark_as_processed(p.summed_grad)
        norms = torch.cat(self._diagnostic_norm_chunks)
        factors = torch.cat(self._diagnostic_clip_factor_chunks)
        if len(norms) == 0:
            quantiles = torch.zeros(3, device=norms.device)
            norm_mean = norm_max = clip_fraction = mean_factor = 0.0
        else:
            quantiles = torch.quantile(
                norms.float(), torch.tensor([0.5, 0.9, 0.99], device=norms.device)
            )
            norm_mean = float(norms.float().mean().item())
            norm_max = float(norms.float().max().item())
            clip_fraction = float((norms > self.max_grad_norm).float().mean().item())
            mean_factor = float(factors.float().mean().item())
        divisor = float(self.expected_batch_size * self.accumulated_iterations)
        self._pending_mechanism_diagnostics = {
            "sample_count": int(len(norms)),
            "preclip_norm_mean": norm_mean,
            "preclip_norm_p50": float(quantiles[0].item()),
            "preclip_norm_p90": float(quantiles[1].item()),
            "preclip_norm_p99": float(quantiles[2].item()),
            "preclip_norm_max": norm_max,
            "clipping_fraction": clip_fraction,
            "mean_clipping_factor": mean_factor,
            "clean_aggregate_norm": clean_aggregate_sq ** 0.5 / divisor,
            "sampled_noise_norm": sampled_noise_sq ** 0.5 / divisor,
            "diagnostic_divisor": divisor,
        }
        self._diagnostic_norm_chunks.clear()
        self._diagnostic_clip_factor_chunks.clear()

    def pop_mechanism_diagnostics(self):
        record = self._pending_mechanism_diagnostics
        self._pending_mechanism_diagnostics = None
        return record

    def scale_grad(self):
        """
        Applies given ``loss_reduction`` to ``p.grad`` or ``p.proj_grad``.

        Does nothing if ``loss_reduction="sum"``. Divides gradients by
        ``self.expected_batch_size`` if ``loss_reduction="mean"``
        """
        if self.loss_reduction == "mean":
            for group in self.original_optimizer.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        state = self.original_optimizer.state[p]
                        # New for Rand Projection
                        if "rank" in group and "projector" in state:
                            p.proj_grad /= self.expected_batch_size * self.accumulated_iterations
                        else:
                            p.grad /= self.expected_batch_size * self.accumulated_iterations

    # New for Rand Projection
    def update_projectors(
        self,
        rand_type,
        *,
        seed_generator=None,
        nested=False,
        max_rank=None,
        refresh=True,
        projection_scale_mode="rank_dependent",
        projection_reference_rank=None,
    ):
        """
        Create random projector object for every galore layer
        (but don't generate the projection matrices)
        Args:
            rand_type (str) : Type of random projection to use, current options are 'orthonormal' and 'gaussian'
        Returns:
            None
        """
        for group in self.original_optimizer.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "rank" in group:
                    if "projector" not in state:
                        state["projector"] = RandProjectorDP(
                            group["rank"],
                            scale=group["scale"],
                            proj_type=group["proj_type"],
                            rand_type=rand_type,
                            nested=nested,
                            max_rank=max_rank,
                            projection_scale_mode=projection_scale_mode,
                            projection_reference_rank=projection_reference_rank,
                        )
                    projector = state["projector"]
                    if projector.seed is None or refresh:
                        projector.update_seed(generator=seed_generator)

    def pre_step(self, closure=None):
        self.privacy_microbatch_index += 1
        skipped = self._check_skip_next_step(pop_next=False)
        noise_before = self.noise_injection_count
        performed = super().pre_step(closure=closure)
        self.last_privacy_trace_event = {
            "microbatch_index": self.privacy_microbatch_index,
            "clip_and_accumulate": True,
            "skip_requested": bool(skipped),
            "noise_injected": self.noise_injection_count == noise_before + 1,
            "optimizer_update": bool(performed),
            "accumulated_iterations_at_hook": (
                int(self.accumulated_iterations) if performed else None
            ),
        }
        return performed

    def zero_grad(self, set_to_none: bool = False):
        """
        Clear gradients.
        Clears ``p.grad``, ``p.grad_sample``, ``p.proj_grad`` and ``p.summed_grad``.
        Notes:
            ``set_to_none`` argument only affects ``p.grad``. ``p.grad_sample`` and
            ``p.summed_grad`` is never zeroed out and always set to None.
            Normal grads can do this, because their shape is always the same.
            Grad samples do not behave like this, as we accumulate gradients from different
            batches in a list
        Args:
            set_to_none: instead of setting to zero, set the grads to None. (only
            affects regular gradients. Per sample gradients are always set to None)
        """
        for p in self.params:
            p.grad_sample = None
            p.proj_grad = None   # New for Rand Projection
            
            if not self._is_last_step_skipped:
                p.summed_grad = None

        self.original_optimizer.zero_grad()
