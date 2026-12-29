"""One-record-at-a-time DP baselines, independent of the modified GRAPE package.

Privacy query: concatenate the actual gradient coordinates, globally clip each
record to C, sum, add one joint isotropic Gaussian, divide by the fixed public
denominator. DP-GRAPE projects only encoder Linear weights, before clipping.
No B-by-d gradient buffer or repeatedly concatenated full-model tensor is used.

DP-GRAPE uses the author's ``std`` orientation and Gaussian standard deviation
1/rank (not 1/sqrt(rank)), independent public projection seeds, and Adam
state in the projected coordinates. Every ``refresh_every`` finished updates,
new bases are drawn BEFORE accumulating the next logical update. Only projected
Adam moments and their bias-correction ages are reset. This is an explicit
correction to the local author trainer, which changes bases without requesting
its optimizer's available ``zero_moments`` option. Therefore this implementation
does not claim the author's exact optimizer trajectory after the first refresh.
All blocks use the same basis throughout one logical update, including empty
updates. This is a mechanism-matched reference, not
an implementation of the author's memory-efficient backward hooks. Timings must
not be advertised as the speed of the author's optimized implementation.

The privacy proof is the ideal real Gaussian mechanism. Secure finite-precision
noise and floating clipping are engineering checks, not an interval proof.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import nn


class BaselineEngine:
    METHODS = {"DP_SGD", "DP_ADAM", "DP_GRAPE"}

    def __init__(self, model: nn.Module, method: str, seed: int, rank: int = 16,
                 lr: float = 1e-3, betas: tuple[float, float] = (.9, .999),
                 eps: float = 1e-8, clip: float = .5,
                 loss_fn: Callable[[nn.Module, Any], torch.Tensor] | None = None,
                 *, accumulation_dtype: torch.dtype = torch.float64,
                 public_diagnostics: bool = False, adam_convention: str = "torch",
                 refresh_every: int = 100):
        if method not in self.METHODS:
            raise ValueError(f"Unknown baseline: {method}")
        if rank < 1 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("rank and learning rate must be positive")
        if not all(0 <= b < 1 for b in betas) or eps <= 0:
            raise ValueError("Invalid Adam parameters")
        if not math.isfinite(clip) or clip <= 0:
            raise ValueError("clip must be positive and finite")
        if accumulation_dtype not in (torch.float32, torch.float64):
            raise ValueError("Only float32/float64 accumulation is supported")
        if adam_convention not in ("torch", "legacy"):
            raise ValueError("adam_convention must be torch or legacy")
        if isinstance(refresh_every, bool) or not isinstance(refresh_every, int) or refresh_every < 0:
            raise ValueError("refresh_every must be a nonnegative integer; zero disables refresh")
        self.model, self.method, self.rank = model, method, int(rank)
        self.seed, self.lr, self.betas = int(seed), float(lr), tuple(betas)
        self.eps, self.clip, self.loss_fn = float(eps), float(clip), loss_fn
        self.accumulation_dtype = accumulation_dtype
        self.adam_convention = adam_convention
        self.public_diagnostics = bool(public_diagnostics)
        self.refresh_every = refresh_every
        self.projection_generation = 0
        self._pending_projection_refreshed = False
        self._pending_reset_projected_blocks = 0
        self.blocks: list[dict[str, Any]] = []
        self.excluded: list[dict[str, Any]] = []
        self.state: dict[str, dict[str, Any]] = {}
        self.step_count = 0
        self.record_count = 0  # Internal only; do not publish private sample sizes.
        self.sums: list[torch.Tensor] | None = None
        self._last_public_diagnostics: dict[str, Any] | None = None
        modules = dict(model.named_modules())
        aliases: dict[int, list[str]] = {}
        for name, p in model.named_parameters(remove_duplicate=False):
            aliases.setdefault(id(p), []).append(name)
        seed_stream = torch.Generator(device="cpu").manual_seed(self.seed)
        # Retain the dedicated public stream without drawing anything extra at
        # initialization. Initial projection seeds remain identical to round10;
        # sampling/noise/default torch RNG streams are never used by refresh.
        self._projection_seed_stream = seed_stream
        for name, parameter in model.named_parameters():
            excluded = name.startswith("roberta.pooler.") or name.startswith("classifier.")
            parameter.requires_grad_(not excluded)
            parameter.grad = None
            if excluded:
                self.excluded.append(dict(name=name, parameter_shape=list(parameter.shape),
                                          aliases=aliases[id(parameter)], reason="unused MLM head"))
                continue
            if parameter.dtype not in (torch.float32, torch.float64):
                raise ValueError("Baseline requires float32 or float64 model parameters")
            module_name, _, leaf = name.rpartition(".")
            projected = (method == "DP_GRAPE" and name.startswith("roberta.encoder.")
                         and leaf == "weight" and parameter.ndim == 2
                         and isinstance(modules.get(module_name), nn.Linear))
            block: dict[str, Any] = dict(name=name, parameter=parameter,
                aliases=aliases[id(parameter)], parameter_shape=tuple(parameter.shape),
                shape=tuple(parameter.shape), projected=projected,
                projection=None, projection_axis=None, projection_seed=None,
                tail=not name.startswith("roberta.encoder."))
            if projected:
                rows, cols = parameter.shape
                if rank > min(rows, cols):
                    raise ValueError(f"rank exceeds a matrix dimension for {name}")
                projection_seed = int(torch.randint(0, 2**32, (), generator=seed_stream,
                                                   dtype=torch.int64))
                generator = torch.Generator(device=parameter.device).manual_seed(projection_seed)
                if rows >= cols:
                    axis, matrix_shape, shape = "right", (rank, cols), (rows, rank)
                else:
                    axis, matrix_shape, shape = "left", (rows, rank), (rank, cols)
                projection = torch.normal(mean=0., std=1. / rank, size=matrix_shape,
                    generator=generator, device=parameter.device, dtype=parameter.dtype)
                block.update(projection=projection, projection_axis=axis,
                             projection_seed=projection_seed, shape=shape)
            block["numel"] = math.prod(block["shape"])
            self.blocks.append(block)
        if not self.blocks:
            raise ValueError("No active parameters")
        self.active = [b["parameter"] for b in self.blocks]
        if len({id(p) for p in self.active}) != len(self.active):
            raise RuntimeError("Shared parameter was counted twice")
        if len({p.device for p in self.active}) != 1:
            raise ValueError("Only a single model device is supported")
        self.device = self.active[0].device
        self.total_coordinates = sum(b["numel"] for b in self.blocks)
        self.parameter_coordinates = sum(p.numel() for p in self.active)

    @staticmethod
    def _project(gradient: torch.Tensor, block: dict[str, Any]) -> torch.Tensor:
        if not block["projected"]:
            return gradient
        matrix = block["projection"]
        if block["projection_axis"] == "right":
            return gradient @ matrix.T
        return matrix.T @ gradient

    @staticmethod
    def _project_back(value: torch.Tensor, block: dict[str, Any]) -> torch.Tensor:
        if not block["projected"]:
            return value
        matrix = block["projection"]
        if block["projection_axis"] == "right":
            return value @ matrix
        return matrix @ value

    def manifest(self) -> list[dict[str, Any]]:
        """Only public architecture and projection metadata; JSON serializable."""
        return [dict(name=b["name"], aliases=list(b["aliases"]),
                     parameter_shape=list(b["parameter_shape"]), shape=list(b["shape"]),
                     projected=b["projected"], projection_axis=b["projection_axis"],
                     projection_seed=b["projection_seed"],
                     projection_generation=self.projection_generation if b["projected"] else None,
                     refresh_every=self.refresh_every if b["projected"] else None,
                     projection_std=1. / self.rank if b["projected"] else None,
                     numel=b["numel"], tail=b["tail"], requires_grad=True)
                for b in self.blocks]

    def begin_step(self) -> None:
        if self.sums is not None:
            raise RuntimeError("Previous logical step has not been finished")
        self._pending_projection_refreshed = False
        self._pending_reset_projected_blocks = 0
        if (self.method == "DP_GRAPE" and self.refresh_every > 0
                and self.step_count > 0 and self.step_count % self.refresh_every == 0):
            self._refresh_projected_blocks()
        self.sums = [torch.zeros(b["shape"], device=self.device,
                                dtype=self.accumulation_dtype) for b in self.blocks]
        self.record_count = 0

    @torch.no_grad()
    def _refresh_projected_blocks(self) -> None:
        """Public refresh after 100/200 completions, before records for 101/201.

        A second moment cannot be transported exactly using only its diagonal.
        Start a new Adam history in each changed coordinate system, while
        retaining original-space Adam history and every model weight. This is
        postprocessing of already protected updates and adds no Gaussian event.
        """
        for block in self.blocks:
            if not block["projected"]:
                continue
            projection_seed = int(torch.randint(0, 2**32, (),
                generator=self._projection_seed_stream, dtype=torch.int64))
            parameter = block["parameter"]
            generator = torch.Generator(device=parameter.device).manual_seed(projection_seed)
            projection = torch.normal(mean=0., std=1. / self.rank,
                size=tuple(block["projection"].shape), generator=generator,
                device=parameter.device, dtype=parameter.dtype)
            block.update(projection=projection, projection_seed=projection_seed)
            # Dropping state initializes moments AND local age to zero when
            # the next protected query is consumed in finish_step.
            self.state.pop(block["name"], None)
            self._pending_reset_projected_blocks += 1
        self.projection_generation += 1
        self._pending_projection_refreshed = True

    def accumulate(self, record: Any) -> None:
        """Merge tied routes in autograd, project, jointly clip, then accumulate.

        No record loss or norm is returned. Diagnostics are available only when
        explicitly enabled for public tests; private training must keep it off.
        """
        if self.sums is None:
            raise RuntimeError("Call begin_step first")
        if self.loss_fn is None:
            output = self.model(**record)
            loss = output.loss if hasattr(output, "loss") else output[0]
        else:
            loss = self.loss_fn(self.model, record)
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise ValueError("loss_fn must return a scalar tensor for one record")
        raw = torch.autograd.grad(loss, self.active, allow_unused=False)
        gradients = [self._project(g.detach(), b) for g, b in zip(raw, self.blocks)]
        del raw, loss
        # dtype= avoids allocating a full-model float64 conversion. Only one
        # double scalar per block is retained; no dense flatten/concatenation.
        squared = [torch.linalg.vector_norm(g, dtype=torch.float64).square()
                   for g in gradients]
        norm = torch.stack(squared).sum().sqrt()
        norm_value = float(norm)
        if not math.isfinite(norm_value):
            raise RuntimeError("Nonfinite per-record gradient")
        margin = 8 * max(torch.finfo(g.dtype).eps for g in gradients)
        coefficient = min(1., self.clip * (1. - margin) / max(norm_value, 1e-300))
        for destination, gradient in zip(self.sums, gradients):
            # Multiplication occurs in accumulation dtype. It avoids a low
            # precision clipped intermediate and keeps no unprotected state.
            destination.add_(gradient, alpha=coefficient)
        self.record_count += 1
        if self.public_diagnostics:
            self._last_public_diagnostics = dict(raw_query_norm=norm_value,
                clip_coefficient=coefficient, clipped_query_norm=norm_value * coefficient)

    @torch.no_grad()
    def finish_step(self, streams: Any, sigma: float, divisor: float = 256.) -> dict[str, Any]:
        """One joint Gaussian release, including empty batches.

        ``streams.noise(shape, device, std, tail=False)`` must provide fresh
        independent Gaussian entries; using independent generators per group is
        also valid. The caller commits exactly one accountant event afterwards.
        """
        if self.sums is None:
            raise RuntimeError("Call begin_step first")
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be nonnegative and finite")
        if not math.isfinite(divisor) or divisor <= 0:
            raise ValueError("A positive fixed public denominator is required")
        self.step_count += 1
        beta1, beta2 = self.betas
        for block, summed in zip(self.blocks, self.sums):
            noise = streams.noise(block["shape"], self.device, sigma * self.clip,
                                  tail=block["tail"])
            if tuple(noise.shape) != tuple(block["shape"]):
                raise RuntimeError("Noise shape mismatch")
            # Conversion follows division, matching real averaged query before
            # floating optimizer arithmetic. Optimizer state sees only this.
            summed.add_(noise)
            query = (summed / divisor).to(dtype=block["parameter"].dtype)
            del noise
            if not bool(torch.isfinite(query).all()):
                raise RuntimeError("Nonfinite protected query")
            if self.method == "DP_SGD":
                direction = query
                step_size = self.lr
            else:
                state = self.state.get(block["name"])
                if state is None:
                    state = dict(exp_avg=torch.zeros_like(query),
                                 exp_avg_sq=torch.zeros_like(query), step=0)
                    self.state[block["name"]] = state
                state["step"] += 1
                bias1 = 1. - beta1**state["step"]
                bias2 = 1. - beta2**state["step"]
                # Publicly fixed Adam convention. ``legacy`` matches the existing
                # H32 carrier and author's dpadamw epsilon placement; ``torch``
                # matches torch.optim.Adam. Neither sees any raw gradient.
                state["exp_avg"].lerp_(query, 1. - beta1)
                state["exp_avg_sq"].mul_(beta2).addcmul_(query, query, value=1. - beta2)
                if self.adam_convention == "legacy":
                    denominator = state["exp_avg_sq"].sqrt().add_(self.eps)
                    step_size = self.lr * math.sqrt(bias2) / bias1
                else:
                    denominator = state["exp_avg_sq"].sqrt().div_(math.sqrt(bias2)).add_(self.eps)
                    step_size = self.lr / bias1
                direction = state["exp_avg"] / denominator
            update = self._project_back(direction, block)
            if tuple(update.shape) != block["parameter_shape"]:
                raise RuntimeError("Projection-back shape mismatch")
            block["parameter"].add_(update, alpha=-step_size)
        self.sums = None
        return dict(optimizer_step=self.step_count, protected_coordinates=self.total_coordinates,
                    gaussian_events=1, fixed_divisor=float(divisor), noise_multiplier=float(sigma),
                    projection_refreshed=self._pending_projection_refreshed,
                    projection_generation=self.projection_generation,
                    projection_refresh_before_step=self.step_count if self._pending_projection_refreshed else None,
                    projection_refresh_policy="reset_projected_moments_and_age" if self.method == "DP_GRAPE" else None,
                    reset_projected_blocks=self._pending_reset_projected_blocks)
