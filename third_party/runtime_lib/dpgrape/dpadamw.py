# Projected AdamW optimizer based on galore_torch.adamw.py

import math
import warnings
from typing import Callable, Iterable, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

from transformers.utils.versions import require_version


class DPAdamW(Optimizer):
    """
    Implements Adam algorithm with weight decay fix as introduced in [Decoupled Weight Decay
    Regularization](https://arxiv.org/abs/1711.05101).

    Parameters:
        params (`Iterable[nn.parameter.Parameter]`):
            Iterable of parameters to optimize or dictionaries defining parameter groups.
        lr (`float`, *optional*, defaults to 0.001):
            The learning rate to use.
        betas (`Tuple[float,float]`, *optional*, defaults to `(0.9, 0.999)`):
            Adam's betas parameters (b1, b2).
        eps (`float`, *optional*, defaults to 1e-06):
            Adam's epsilon for numerical stability.
        weight_decay (`float`, *optional*, defaults to 0.0):
            Decoupled weight decay to apply.
        correct_bias (`bool`, *optional*, defaults to `True`):
            Whether or not to correct bias in Adam (for instance, in Bert TF repository they use `False`).
        no_deprecation_warning (`bool`, *optional*, defaults to `False`):
            A flag used to disable the deprecation warning (set to `True` to disable the warning).
    """

    def __init__(
        self,
        params: Iterable[nn.parameter.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
        dp_bias_correction: float = 0,
        no_deprecation_warning: bool = False,
    ):
        if not no_deprecation_warning:
            warnings.warn(
                "This implementation of AdamW is deprecated and will be removed in a future version. Use the PyTorch"
                " implementation torch.optim.AdamW instead, or set `no_deprecation_warning=True` to disable this"
                " warning",
                FutureWarning,
            )
        require_version("torch>=1.5.0")  # add_ with alpha
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr} - should be >= 0.0")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[0]} - should be in [0.0, 1.0)")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[1]} - should be in [0.0, 1.0)")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps} - should be >= 0.0")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay, "correct_bias": correct_bias, "dp_bias_correction": dp_bias_correction}
        super().__init__(params, defaults)
        self.capture_update_diagnostics = False
        self.last_noisy_projected_grad_l2 = None
        self.last_projected_parameter_update_l2 = None
        self.last_diagnostic_projected_parameters = 0
        self.last_active_moment_l2 = None
        self.expansion_state_strategy = "zero_pad"
        self.expansion_old_rank = None
        self.expansion_new_rank = None
        self.expansion_switch_step = None
        self.last_expansion_diagnostics = None
        self.capture_dpsafe_signals = False
        self.last_dpsafe_signals = None
        self._dpsafe_previous_projected_grads = None

    @staticmethod
    def expansion_ramp_alpha(k):
        """Public, data-independent 10-step linear expansion ramp."""
        return min(max(int(k), 0) / 10.0, 1.0)

    @staticmethod
    def _unique_rank_axis(tensor, rank):
        axes = [axis for axis, size in enumerate(tensor.shape) if size == int(rank)]
        if len(axes) != 1:
            raise RuntimeError(
                f"Cannot uniquely identify rank axis in shape={tuple(tensor.shape)}, "
                f"rank={rank}, axes={axes}"
            )
        return axes[0]

    @staticmethod
    def _coordinate_norm_sq(tensor, axis, start, length):
        values = tensor.narrow(axis, start, length)
        return float(torch.sum(values.float() ** 2).item())

    @torch.no_grad()
    def step(self, zero_moments: bool = False, skip_project: bool = False, closure: Callable = None):
        """
        Performs a single optimization step.

        Arguments:
            zero_moments: If true, zeros out moments (do this when using new SVD) (old)
            closure (`Callable`, *optional*): A closure that reevaluates the model and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        capture_diagnostics = bool(self.capture_update_diagnostics)
        noisy_projected_grad_sq = 0.0
        projected_parameter_update_sq = 0.0
        diagnostic_projected_parameters = 0
        active_moment_sq = 0.0
        expansion_counts = 0
        expansion_alphas = set()
        old_proposal_sq = 0.0
        old_applied_sq = 0.0
        new_proposal_sq = 0.0
        new_applied_sq = 0.0
        total_proposal_sq = 0.0
        total_applied_sq = 0.0
        old_m_before_sq = old_m_after_sq = 0.0
        old_v_before_sq = old_v_after_sq = 0.0
        new_m_before_sq = new_m_after_sq = 0.0
        new_v_before_sq = new_v_after_sq = 0.0
        parameter_update_match_max_abs_error = 0.0
        dpsafe_enabled = bool(self.capture_dpsafe_signals)
        dpsafe_noisy_sq = 0.0
        dpsafe_adjacent_dot = 0.0
        dpsafe_previous_sq = 0.0
        dpsafe_mhat_sq = 0.0
        dpsafe_vhat_sum = 0.0
        dpsafe_current_projected_grads = []
        dpsafe_projected_parameters = 0

        for group in self.param_groups:
            for p in group["params"]:

                state = self.state[p]
                if p.grad is None:
                    continue

                if "rank" in group and "projector" in state and not skip_project:
                    grad = p.proj_grad
                    # Put larger dim first
                    if grad.shape[0] < grad.shape[1]:
                        grad = grad.t()
                    if capture_diagnostics:
                        noisy_projected_grad_sq += float(torch.sum(grad.float() ** 2).item())
                        diagnostic_projected_parameters += 1
                    if dpsafe_enabled:
                        grad_f = grad.detach().float()
                        dpsafe_noisy_sq += float(torch.sum(grad_f ** 2).item())
                        previous = (
                            self._dpsafe_previous_projected_grads[dpsafe_projected_parameters]
                            if self._dpsafe_previous_projected_grads is not None
                            else None
                        )
                        if previous is not None:
                            dpsafe_adjacent_dot += float(torch.sum(grad_f * previous).item())
                            dpsafe_previous_sq += float(torch.sum(previous ** 2).item())
                        dpsafe_current_projected_grads.append(grad_f.clone())
                        dpsafe_projected_parameters += 1
                else:
                    grad = p.grad

                if "step" not in state:
                    state["step"] = 0
                
                if 'dim' not in group:
                    group['dim'] = 2

                # State initialization (or zeroing moments when switching subspaces)
                # Also need to reset step so bias correction is done correctly
                if "exp_avg" not in state or zero_moments:
                    # Exponential moving average of gradient values
                    state["exp_avg"] = torch.zeros_like(grad)
                    # Exponential moving average of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(grad)

                    state["step"] = 0

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]

                state["step"] += 1

                expansion_step = (
                    int(state["step"]) - int(self.expansion_switch_step)
                    if self.expansion_switch_step is not None
                    else None
                )
                expansion_diagnostic = bool(
                    capture_diagnostics
                    and "rank" in group
                    and "projector" in state
                    and self.expansion_old_rank is not None
                    and self.expansion_new_rank is not None
                    and int(group["rank"]) == int(self.expansion_new_rank)
                    and expansion_step is not None
                    and 1 <= expansion_step <= 20
                )
                rank_axis = None
                if expansion_diagnostic:
                    rank_axis = self._unique_rank_axis(exp_avg, self.expansion_new_rank)
                    old_m_before_sq += self._coordinate_norm_sq(
                        exp_avg, rank_axis, 0, self.expansion_old_rank
                    )
                    old_v_before_sq += self._coordinate_norm_sq(
                        exp_avg_sq, rank_axis, 0, self.expansion_old_rank
                    )
                    new_m_before_sq += self._coordinate_norm_sq(
                        exp_avg,
                        rank_axis,
                        self.expansion_old_rank,
                        self.expansion_new_rank - self.expansion_old_rank,
                    )
                    new_v_before_sq += self._coordinate_norm_sq(
                        exp_avg_sq,
                        rank_axis,
                        self.expansion_old_rank,
                        self.expansion_new_rank - self.expansion_old_rank,
                    )

                # Decay the first and second moment running average coefficient
                # In-place operations to update the averages at the same time
                exp_avg.mul_(beta1).add_(grad, alpha=(1.0 - beta1))
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                if dpsafe_enabled and "rank" in group and "projector" in state:
                    bias1 = 1.0 - beta1 ** int(state["step"])
                    bias2 = 1.0 - beta2 ** int(state["step"])
                    dpsafe_mhat_sq += float(
                        torch.sum((exp_avg.float() / bias1) ** 2).item()
                    )
                    dpsafe_vhat_sum += float(
                        torch.sum(exp_avg_sq.float() / bias2).item()
                    )
                if capture_diagnostics and "rank" in group and "projector" in state:
                    active_moment_sq += float(torch.sum(exp_avg.float() ** 2).item())
                if expansion_diagnostic:
                    old_m_after_sq += self._coordinate_norm_sq(
                        exp_avg, rank_axis, 0, self.expansion_old_rank
                    )
                    old_v_after_sq += self._coordinate_norm_sq(
                        exp_avg_sq, rank_axis, 0, self.expansion_old_rank
                    )
                    new_m_after_sq += self._coordinate_norm_sq(
                        exp_avg,
                        rank_axis,
                        self.expansion_old_rank,
                        self.expansion_new_rank - self.expansion_old_rank,
                    )
                    new_v_after_sq += self._coordinate_norm_sq(
                        exp_avg_sq,
                        rank_axis,
                        self.expansion_old_rank,
                        self.expansion_new_rank - self.expansion_old_rank,
                    )
                
                # DP-bias correct denom
                if group['dp_bias_correction'] != 0:
                    if "rank" in group and "projector" in state:  # Galore params, correct the bias correction term with singular values
                        galore_dp_bias_correction = torch.pow(torch.sqrt(torch.pow(state["projector"].s, -1) * group['dp_bias_correction']), 2)
                        denom = (torch.max(exp_avg_sq - galore_dp_bias_correction, torch.zeros(exp_avg_sq.shape, device=exp_avg_sq.device) + 5e-8)).sqrt() 
                    else:
                        denom = (torch.max(exp_avg_sq - group['dp_bias_correction'], torch.zeros(exp_avg_sq.shape, device=exp_avg_sq.device) + 5e-8)).sqrt()   
                else:
                    # Original denom
                    denom = exp_avg_sq.sqrt().add_(group["eps"])

                step_size = group["lr"]
                if group["correct_bias"]:  # No bias correction for Bert
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    step_size = step_size * math.sqrt(bias_correction2) / bias_correction1

                # compute norm gradient
                norm_grad = exp_avg / denom

                # GaLore Projection Back
                if "rank" in group and "projector" in state and not skip_project:
                    # Generate projection matrix, use
                    state["projector"].generate(p.shape, p.dtype, p.device)
                    proposal_norm_grad = state["projector"].project_back(norm_grad)
                    if proposal_norm_grad.shape != p.shape:
                        proposal_norm_grad = proposal_norm_grad.t()
                    applied_norm_grad = proposal_norm_grad
                    if expansion_diagnostic:
                        old_low = torch.zeros_like(norm_grad)
                        old_low.narrow(
                            rank_axis, 0, self.expansion_old_rank
                        ).copy_(
                            norm_grad.narrow(rank_axis, 0, self.expansion_old_rank)
                        )
                        new_low = norm_grad - old_low
                        old_full = state["projector"].project_back(old_low)
                        new_full = state["projector"].project_back(new_low)
                        if old_full.shape != p.shape:
                            old_full = old_full.t()
                        if new_full.shape != p.shape:
                            new_full = new_full.t()
                        alpha = (
                            self.expansion_ramp_alpha(expansion_step)
                            if self.expansion_state_strategy == "newcoord_ramp10"
                            else 1.0
                        )
                        if self.expansion_state_strategy == "newcoord_ramp10" and alpha < 1.0:
                            applied_norm_grad = old_full + new_full * alpha
                        old_update = old_full.float() * step_size
                        new_update = new_full.float() * step_size
                        proposal_update = proposal_norm_grad.float() * step_size
                        applied_update = applied_norm_grad.float() * step_size
                        expansion_counts += 1
                        expansion_alphas.add(alpha)
                        old_proposal_sq += float(torch.sum(old_update ** 2).item())
                        old_applied_sq += float(torch.sum(old_update ** 2).item())
                        new_proposal_sq += float(torch.sum(new_update ** 2).item())
                        new_applied_sq += float(torch.sum((new_update * alpha) ** 2).item())
                        total_proposal_sq += float(torch.sum(proposal_update ** 2).item())
                        total_applied_sq += float(torch.sum(applied_update ** 2).item())
                    # Delete projection matrix
                    state["projector"].clear_projection_matrix()
                    if capture_diagnostics:
                        projected_parameter_update_sq += float(
                            torch.sum((applied_norm_grad.float() * step_size) ** 2).item()
                        )
                    if expansion_diagnostic:
                        parameter_before = p.detach().clone()
                        p.add_(applied_norm_grad, alpha=-step_size)
                        expected_delta = applied_norm_grad * step_size
                        parameter_update_match_max_abs_error = max(
                            parameter_update_match_max_abs_error,
                            float(
                                torch.max(
                                    torch.abs((parameter_before - p) - expected_delta)
                                ).item()
                            ),
                        )
                    else:
                        p.add_(applied_norm_grad, alpha=-step_size)
                else:
                    p.add_(norm_grad, alpha=-step_size)

                # Just adding the square of the weights to the loss function is *not*
                # the correct way of using L2 regularization/weight decay with Adam,
                # since that will interact with the m and v parameters in strange ways.
                #
                # Instead we want to decay the weights in a manner that doesn't interact
                # with the m/v parameters. This is equivalent to adding the square
                # of the weights to the loss with plain (non-momentum) SGD.
                # Add weight decay at the end (fixed version)
                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))

                state["done_batch0"] = True

        if capture_diagnostics:
            self.last_noisy_projected_grad_l2 = math.sqrt(noisy_projected_grad_sq)
            self.last_projected_parameter_update_l2 = math.sqrt(projected_parameter_update_sq)
            self.last_diagnostic_projected_parameters = diagnostic_projected_parameters
            self.last_active_moment_l2 = math.sqrt(active_moment_sq)
            if expansion_counts:
                if len(expansion_alphas) != 1:
                    raise RuntimeError(
                        f"Projected parameters used inconsistent ramp factors: {expansion_alphas}"
                    )
                alpha = next(iter(expansion_alphas))
                new_proposal_l2 = math.sqrt(new_proposal_sq)
                new_applied_l2 = math.sqrt(new_applied_sq)
                total_applied_l2 = math.sqrt(total_applied_sq)
                ratio = (
                    new_applied_l2 / new_proposal_l2
                    if new_proposal_l2 > 0
                    else 1.0
                )
                if abs(ratio - alpha) > 2e-6:
                    raise RuntimeError(
                        f"Applied/proposal new-coordinate ratio {ratio} != alpha {alpha}"
                    )
                self.last_expansion_diagnostics = {
                    "expansion_strategy": self.expansion_state_strategy,
                    "expansion_step": expansion_step,
                    "expansion_alpha": alpha,
                    "old_proposal_update_norm": math.sqrt(old_proposal_sq),
                    "old_applied_update_norm": math.sqrt(old_applied_sq),
                    "new_proposal_update_norm": new_proposal_l2,
                    "new_applied_update_norm": new_applied_l2,
                    "new_applied_proposal_ratio": ratio,
                    "total_proposal_update_norm": math.sqrt(total_proposal_sq),
                    "total_applied_update_norm": total_applied_l2,
                    "q_new_applied": (
                        new_applied_l2 / total_applied_l2
                        if total_applied_l2 > 0
                        else 0.0
                    ),
                    "old_m_before_norm": math.sqrt(old_m_before_sq),
                    "old_m_after_norm": math.sqrt(old_m_after_sq),
                    "old_v_before_norm": math.sqrt(old_v_before_sq),
                    "old_v_after_norm": math.sqrt(old_v_after_sq),
                    "new_m_before_norm": math.sqrt(new_m_before_sq),
                    "new_m_after_norm": math.sqrt(new_m_after_sq),
                    "new_v_before_norm": math.sqrt(new_v_before_sq),
                    "new_v_after_norm": math.sqrt(new_v_after_sq),
                    "parameter_update_match_max_abs_error": parameter_update_match_max_abs_error,
                    "expansion_diagnostic_projected_parameters": expansion_counts,
                }
            else:
                self.last_expansion_diagnostics = None
        if dpsafe_enabled:
            self.last_dpsafe_signals = {
                "noisy_grad_sq": dpsafe_noisy_sq,
                "previous_noisy_grad_sq": dpsafe_previous_sq,
                "adjacent_noisy_grad_dot": dpsafe_adjacent_dot,
                "mhat_sq": dpsafe_mhat_sq,
                "vhat_sum": dpsafe_vhat_sum,
                "projected_parameters": dpsafe_projected_parameters,
                "has_previous": self._dpsafe_previous_projected_grads is not None,
            }
            self._dpsafe_previous_projected_grads = dpsafe_current_projected_grads
        self.capture_update_diagnostics = False

        return loss

    def zero_grad(self, set_to_none: bool = True):  
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    p.grad = None
                    if p.proj_grad is not None:
                        p.proj_grad = None
