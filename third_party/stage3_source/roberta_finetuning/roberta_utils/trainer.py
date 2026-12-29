"""The Trainer class, to easily train a 🤗 Transformers from scratch or finetune it on a new task."""

import collections
import csv
import gzip
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from packaging import version
from torch import nn
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.sampler import RandomSampler, SequentialSampler
from torch.optim.lr_scheduler import LambdaLR
import math
import time

import transformers
from transformers.file_utils import is_datasets_available, is_in_notebook #, is_torch_tpu_available
#from transformers.utils import is_torch_tpu_available
#from transformers.utils import is_torch_xla_available
from transformers.integrations import (
    is_comet_available,
    is_optuna_available,
    is_ray_available,
    is_tensorboard_available,
    is_wandb_available,
)
from transformers.optimization import AdamW, get_linear_schedule_with_warmup, get_scheduler

from transformers.trainer_callback import (
    DefaultFlowCallback,
    ProgressCallback,
)
from transformers.trainer_utils import (
    default_compute_objective,
)
from transformers.training_args import TrainingArguments
from transformers.utils import logging
from logging import FileHandler, Formatter
from transformers.trainer_utils import TrainOutput

from tqdm import tqdm, trange
from torch.optim import SGD
import torch.nn.functional as F

from .linearhead_trainer import LinearHeadTrainer
from transformers.trainer_callback import TrainerState

import copy

from opacus.accountants.utils import get_noise_multiplier
from opacus.distributed import DifferentiallyPrivateDistributedDataParallel as DPDDP
from opacus import PrivacyEngine

from dpgrape.dpadamw import DPAdamW as DPGrapeAdamW
from dpgrape.privacy.privacy_engine_modified import PrivacyEngineModified

from opacus.utils.module_utils import has_trainable_params

from accelerate import Accelerator

from experiments.dynamic_carrier_b3 import B3Config, DynamicCarrierController
from experiments.private_adam_basis_b4 import B4Config, PrivateAdamBasisController
from experiments.private_adam_basis_b41 import B41Config, ExactHistoryController
from experiments.private_preadam_denoise_b42 import B42Config, PreadamDenoiseController
from experiments.oracle_and_batch_b5 import (
    B5Config, BufferedBatchIterator, TrainContext, build_controller as build_b5_controller,
    parse_windows as parse_b5_windows,
)
from experiments.stage3_projection_closure import (
    apply_private_carrier_mode,
    build_parameter_records,
    finalize_parameter_records,
    projected_entries_from_records,
    summarize_parameter_records,
    validate_roberta_sst2_contract,
    write_parameter_manifest,
)
from experiments.stage3_tail_mechanism import (
    apply_tail_mechanism_mode,
    finalize_tail_mechanism_records,
    is_tail_mechanism_mode,
    projected_entries_for_tail_mode,
    summarize_tail_mechanism_records,
    validate_tail_mechanism_contract,
    write_tail_role_manifest,
)


_use_native_amp = False
_use_apex = False

DEFAULT_CALLBACKS = [DefaultFlowCallback]
DEFAULT_PROGRESS_CALLBACK = ProgressCallback

if is_in_notebook():
    from transformers.utils.notebook import NotebookProgressCallback

    DEFAULT_PROGRESS_CALLBACK = NotebookProgressCallback

# Check if Pytorch version >= 1.6 to switch between Native AMP and Apex
if version.parse(torch.__version__) < version.parse("1.6"):
    from transformers.file_utils import is_apex_available

    if is_apex_available():
        from apex import amp
    _use_apex = True
else:
    _use_native_amp = True
    from torch.cuda.amp import autocast

if version.parse(torch.__version__) < version.parse("1.2"):
    _use_ddp_no_sync = False
else:
    _use_ddp_no_sync = True

if is_datasets_available():
    import datasets

#if is_torch_xla_available():
#    import torch_xla.core.xla_model as xm
#    import torch_xla.debug.metrics as met
#    import torch_xla.distributed.parallel_loader as pl

if is_tensorboard_available():
    from transformers.integrations import TensorBoardCallback

    DEFAULT_CALLBACKS.append(TensorBoardCallback)


if is_wandb_available():
    from transformers.integrations import WandbCallback

    DEFAULT_CALLBACKS.append(WandbCallback)

if is_comet_available():
    from transformers.integrations import CometCallback

    DEFAULT_CALLBACKS.append(CometCallback)

if is_optuna_available():
    import optuna

if is_ray_available():
    from ray import tune

logger = logging.get_logger(__name__)
logger.setLevel(logging.INFO)

########## The above part is copied from Transformers' trainer (3.4.0) ##########

def default_dev_objective(metrics):
    """
    Objective used for picking the best model on development sets
    """
    if "eval_mnli/acc" in metrics:
        return metrics["eval_mnli/acc"]
    elif "eval_mnli-mm/acc" in metrics:
        return metrics["eval_mnli-mm/acc"]
    elif "eval_f1" in metrics:
        return metrics["eval_f1"]
    elif "eval_mcc" in metrics:
        return metrics["eval_mcc"]
    elif "eval_pearson" in metrics:
        return metrics["eval_pearson"]
    elif "eval_acc" in metrics:
        return metrics["eval_acc"]

    raise Exception("No metric founded for {}".format(metrics))


def dpzero_clip(loss_diff, C=1.):
    tmp = torch.min(torch.ones_like(loss_diff), torch.div(C * torch.ones_like(loss_diff), torch.abs(loss_diff)))
    return torch.mul(tmp, loss_diff)

class Trainer(LinearHeadTrainer):
    def _get_train_sampler(self):
        if getattr(self.args, "tail_scale_public_probe", False):
            return SequentialSampler(self.train_dataset)
        if any(getattr(self.args, name, None) not in {None, "", "disabled"} for name in (
            "tail_mechanism_public_probe_path", "tail_mechanism_public_update_path"
        )):
            return SequentialSampler(self.train_dataset)
        sampler = super()._get_train_sampler()
        self._s4_requested_sampler = type(sampler).__name__
        return sampler

    """
    Adding some functions based on Transformers' Trainer class.
    """

    def _b3_enabled(self):
        return getattr(self.args, "b3_mode", "disabled") in {"preflight", "dynamic"}

    def _b4_enabled(self):
        return getattr(self.args, "b4_mode", "disabled") in {"smoke", "formal"}

    def _b41_enabled(self):
        return getattr(self.args, "b41_mode", "disabled") in {
            "common", "branch", "smoke_common", "smoke_branch"
        }

    def _b42_enabled(self):
        return getattr(self.args, "b42_mode", "disabled") in {
            "common", "branch", "smoke_common", "smoke_branch"
        }

    def _b5_enabled(self):
        return getattr(self.args, "b5_mode", "disabled") in {
            "phaseO", "phaseD", "smoke_O", "smoke_D"
        }

    @staticmethod
    def _private_carrier_tensor_sha256(parameter):
        raw = parameter.detach().cpu().contiguous().numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    def _capture_private_carrier_frozen_checksums(self):
        if (
            not getattr(self.args, "private_carrier_strict_contract", False)
            or getattr(self.args, "private_carrier_mode", "current") == "current"
        ):
            self._private_carrier_frozen_checksums = {}
            self._private_carrier_frozen_check_done = True
            return
        self._private_carrier_frozen_checksums = {
            str(record["parameter_name"]): self._private_carrier_tensor_sha256(
                record["parameter"]
            )
            for record in self.private_carrier_records
            if (
                str(record.get("update_role", "frozen")) == "frozen"
                if is_tail_mechanism_mode(getattr(self.args, "private_carrier_mode", ""))
                else not bool(record["requires_grad"])
            )
        }
        self._private_carrier_frozen_check_done = False
        logger.info(
            "Private carrier frozen checksum baseline: tensors=%d",
            len(self._private_carrier_frozen_checksums),
        )

    def _validate_private_carrier_frozen_checksums_once(self):
        if getattr(self, "_private_carrier_frozen_check_done", True):
            return
        changed = []
        for record in self.private_carrier_records:
            if is_tail_mechanism_mode(getattr(self.args, "private_carrier_mode", "")):
                if str(record.get("update_role")) != "frozen":
                    continue
            elif bool(record["requires_grad"]):
                continue
            name = str(record["parameter_name"])
            if self._private_carrier_tensor_sha256(record["parameter"]) != (
                self._private_carrier_frozen_checksums[name]
            ):
                changed.append(name)
        if changed:
            raise RuntimeError(
                "Frozen private-carrier parameters changed after the first update: "
                + ", ".join(changed[:10])
            )
        self._private_carrier_frozen_check_done = True
        logger.info(
            "Private carrier frozen checksum verified after first update: tensors=%d",
            len(self._private_carrier_frozen_checksums),
        )

    def _b5_context(self, model, optimizer, step_iterator=None, train_dataloader=None):
        """Everything the B5 controllers need from the trainer at a hook point."""
        return TrainContext(
            model=model,
            optimizer=optimizer,
            loss_fn=lambda module, inputs: self.compute_loss(module, self._prepare_inputs(inputs)),
            accumulation=int(self.args.gradient_accumulation_steps),
            step_iterator=step_iterator,
            train_dataloader=train_dataloader,
            generators={
                "noise": self._experiment_noise_generator,
                "projector": self._experiment_projector_generator,
            },
        )

    def _load_b41_checkpoint(self, path, model, optimizer, scheduler, privacy_engine,
                             noise_generator, projector_generator):
        """Restore the exact common-prefix state from a gzip-full checkpoint."""
        source = Path(path)
        raw_path = Path(f"/dev/shm/b41_resume_{os.getpid()}.pt")
        try:
            with gzip.open(source, "rb") as packed, raw_path.open("wb") as raw:
                shutil.copyfileobj(packed, raw, length=8 * 1024 * 1024)
            payload = torch.load(raw_path, map_location="cpu", weights_only=False)
        finally:
            if raw_path.exists():
                raw_path.unlink()
        if payload.get("format_version") != 1 or int(payload["global_step"]) <= 0:
            raise RuntimeError("Unsupported B4.1 common-prefix checkpoint")
        model.load_state_dict(payload["model"], strict=True)
        optimizer.original_optimizer.load_state_dict(payload["optimizer"])
        # Optimizer deserialization restores projector objects inside optimizer
        # state. Re-link the model's per-sample projection hooks to those exact
        # objects before the branch controller changes their bases/ranks.
        model.update_projectors(optimizer)
        scheduler.load_state_dict(payload["scheduler"])
        privacy_engine.accountant.load_state_dict(payload["accountant"])
        random.setstate(payload["python_rng_state"])
        np.random.set_state(payload["numpy_rng_state"])
        torch.set_rng_state(payload["torch_cpu_rng_state"])
        torch.cuda.set_rng_state_all(payload["torch_cuda_rng_state_all"])
        noise_generator.set_state(payload["dp_noise_generator_state"])
        projector_generator.set_state(payload["projector_generator_state"])
        optimizer.noise_injection_count = int(payload["optimizer_wrapper"]["noise_injection_count"])
        optimizer.privacy_microbatch_index = int(payload["optimizer_wrapper"]["privacy_microbatch_index"])
        logger.warning("B4.1 restored exact common prefix: step=%d epoch=%d physical=%d",
                       payload["global_step"], payload["epoch"],
                       payload["physical_batches_completed_in_epoch"])
        return payload

    def _load_b42_checkpoint(self, path, model, optimizer, scheduler, privacy_engine,
                             noise_generator, projector_generator):
        """Restore the exact B4.2 common-prefix state from a gzip-full checkpoint."""
        source = Path(path)
        raw_path = Path(f"/dev/shm/b42_resume_{os.getpid()}.pt")
        try:
            with gzip.open(source, "rb") as packed, raw_path.open("wb") as raw:
                shutil.copyfileobj(packed, raw, length=8 * 1024 * 1024)
            payload = torch.load(raw_path, map_location="cpu", weights_only=False)
        finally:
            if raw_path.exists():
                raw_path.unlink()
        if payload.get("format_version") != 1 or int(payload["global_step"]) <= 0:
            raise RuntimeError("Unsupported B4.2 common-prefix checkpoint")
        controller_payload = payload.get("b42_controller", {})
        if controller_payload.get("contains_prenoise_private_value") is not False:
            raise RuntimeError("B4.2 checkpoint lacks the no-pre-noise privacy invariant")
        model.load_state_dict(payload["model"], strict=True)
        optimizer.original_optimizer.load_state_dict(payload["optimizer"])
        model.update_projectors(optimizer)
        scheduler.load_state_dict(payload["scheduler"])
        privacy_engine.accountant.load_state_dict(payload["accountant"])
        random.setstate(payload["python_rng_state"])
        np.random.set_state(payload["numpy_rng_state"])
        torch.set_rng_state(payload["torch_cpu_rng_state"])
        torch.cuda.set_rng_state_all(payload["torch_cuda_rng_state_all"])
        noise_generator.set_state(payload["dp_noise_generator_state"])
        projector_generator.set_state(payload["projector_generator_state"])
        wrapper = payload["optimizer_wrapper"]
        optimizer.noise_injection_count = int(wrapper["noise_injection_count"])
        optimizer.privacy_microbatch_index = int(wrapper["privacy_microbatch_index"])
        optimizer.b42_preadam_capture_count = int(wrapper.get("b42_preadam_capture_count", 0))
        logger.warning("B4.2 restored exact common prefix: step=%d epoch=%d physical=%d",
                       payload["global_step"], payload["epoch"],
                       payload["physical_batches_completed_in_epoch"])
        return payload

    def _rank_schedule_spec(self):
        schedules = {
            "fixed16_reset": (16, 16, False, "rank_dependent"),
            "high24_to_low8": (24, 8, False, "rank_dependent"),
            "low8_to_high24": (8, 24, False, "rank_dependent"),
            "nested_fixed16": (16, 16, True, "rank_dependent"),
            "nested_high24_to_low8": (24, 8, True, "rank_dependent"),
            "nested_low8_to_high24": (8, 24, True, "rank_dependent"),
            "fixedscale_fixed16": (16, 16, True, "fixed_reference"),
            "fixedscale_high24_to_low8": (24, 8, True, "fixed_reference"),
            "fixedscale_low8_to_high24": (8, 24, True, "fixed_reference"),
            "fixedscale_fixed1": (1, 1, True, "fixed_reference"),
            "fixedscale_fixed2": (2, 2, True, "fixed_reference"),
            "fixedscale_fixed4": (4, 4, True, "fixed_reference"),
            "fixedscale_fixed8": (8, 8, True, "fixed_reference"),
            "fixedscale_fixed24": (24, 24, True, "fixed_reference"),
        }
        schedule = self.args.rank_schedule
        if schedule in ("", "none", None):
            return None
        if schedule not in schedules:
            raise ValueError(
                f"Unsupported rank_schedule={schedule!r}; expected one of none, "
                f"{', '.join(schedules)}"
            )
        fixed_schedules = {
            "fixedscale_fixed1",
            "fixedscale_fixed2",
            "fixedscale_fixed4",
            "fixedscale_fixed8",
            "fixedscale_fixed16",
            "fixedscale_fixed24",
        }
        if schedule not in fixed_schedules and not 0 < self.args.switch_step < self.args.max_steps:
            raise ValueError(
                f"switch_step must be strictly between 0 and max_steps: "
                f"switch_step={self.args.switch_step}, max_steps={self.args.max_steps}"
            )
        phase1_rank, phase2_rank, nested, scale_mode = schedules[schedule]
        if self.args.projection_scale_mode != scale_mode:
            raise ValueError(
                f"Schedule {schedule} requires projection_scale_mode={scale_mode}, "
                f"got {self.args.projection_scale_mode}"
            )
        if scale_mode == "fixed_reference" and self.args.projection_reference_rank != 16:
            raise ValueError("Experiment 4.1 fixed-reference schedules require reference rank 16")
        expansion_strategy = self.args.expansion_state_strategy
        if expansion_strategy not in (
            "zero_pad",
            "vmean_warmstart",
            "newcoord_ramp10",
        ):
            raise ValueError(
                f"Unsupported expansion_state_strategy={expansion_strategy!r}"
            )
        if expansion_strategy != "zero_pad" and schedule not in (
            "fixedscale_low8_to_high24",
            "fixedscale_fixed8",
        ):
            raise ValueError(
                f"Expansion strategy {expansion_strategy} is only valid for "
                "fixedscale_low8_to_high24"
            )
        return {
            "schedule": schedule,
            "phase1_rank": phase1_rank,
            "phase2_rank": phase2_rank,
            "nested": nested,
            "scale_mode": scale_mode,
            "reference_rank": self.args.projection_reference_rank,
            "expansion_state_strategy": expansion_strategy,
            "fixed_schedule": phase1_rank == phase2_rank,
        }

    def _experiment_eval_step_set(self):
        if self.args.experiment_eval_steps.strip() in ("", "disabled"):
            return None
        steps = {
            int(value.strip())
            for value in self.args.experiment_eval_steps.split(",")
            if value.strip()
        }
        if not steps or min(steps) < 0 or max(steps) > self.args.max_steps:
            raise ValueError(
                f"Invalid experiment_eval_steps={self.args.experiment_eval_steps!r} "
                f"for max_steps={self.args.max_steps}"
            )
        return steps

    def _experiment_checkpoint_step_set(self):
        raw = self.args.experiment_checkpoint_steps.strip()
        if raw in ("", "disabled"):
            return set()
        steps = {int(value.strip()) for value in raw.split(",") if value.strip()}
        if min(steps) <= 0 or max(steps) > self.args.max_steps:
            raise ValueError(
                f"Invalid experiment_checkpoint_steps={raw!r} for max_steps={self.args.max_steps}"
            )
        if steps and not self.args.experiment_checkpoint_dir:
            raise ValueError("experiment_checkpoint_dir is required when checkpoint steps are set")
        return steps

    @staticmethod
    def _sha256_file(path):
        digest = hashlib.sha256()
        with open(path, "rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _save_experiment_checkpoint(
        self,
        model,
        optimizer,
        scheduler,
        privacy_engine,
        noise_generator,
        projector_generator,
        epoch,
        physical_batches_completed_in_epoch,
        epoch_start_cpu_rng_state,
    ):
        directory = Path(self.args.experiment_checkpoint_dir)
        directory.mkdir(parents=True, exist_ok=True)
        raw_path = Path(
            f"/dev/shm/exp5_checkpoint_{os.getpid()}_{self.state.global_step:03d}.pt"
        )
        original = optimizer.original_optimizer
        previous = getattr(original, "_dpsafe_previous_projected_grads", None)
        payload = {
            "format_version": 1,
            "global_step": int(self.state.global_step),
            "epoch": int(epoch),
            "physical_batches_completed_in_epoch": int(physical_batches_completed_in_epoch),
            "model": model.state_dict(),
            "optimizer": original.state_dict(),
            "scheduler": scheduler.state_dict(),
            "accountant": privacy_engine.accountant.state_dict(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_cpu_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_state_all": torch.cuda.get_rng_state_all(),
            "epoch_start_cpu_rng_state": epoch_start_cpu_rng_state,
            "dp_noise_generator_state": noise_generator.get_state(),
            "projector_generator_state": projector_generator.get_state(),
            "active_rank": sorted(
                {int(group["rank"]) for group in original.param_groups if "rank" in group}
            ),
            "projector_summary": self._projected_state_summary(optimizer),
            "candidate_previous_projected_grads": previous,
            "optimizer_wrapper": {
                "noise_injection_count": int(optimizer.noise_injection_count),
                "privacy_microbatch_index": int(optimizer.privacy_microbatch_index),
                "b42_preadam_capture_count": int(
                    getattr(optimizer, "b42_preadam_capture_count", 0)
                ),
            },
        }
        if self._b42_enabled():
            payload["b42_controller"] = self._b42_controller.checkpoint_payload()
        if raw_path.exists():
            raw_path.unlink()
        torch.save(payload, raw_path)
        check = torch.load(raw_path, map_location="cpu")
        if int(check["global_step"]) != self.state.global_step:
            raise RuntimeError("Atomic checkpoint validation failed")
        del check
        raw_digest = self._sha256_file(raw_path)
        previous_raw = getattr(self, "_experiment_previous_checkpoint_raw", None)
        previous_step = getattr(self, "_experiment_previous_checkpoint_step", None)
        if previous_raw is None:
            final_path = directory / f"step_{self.state.global_step:03d}.full.pt.gz"
            temp_path = directory / f".{final_path.name}.tmp"
            with raw_path.open("rb") as source, gzip.open(temp_path, "wb", compresslevel=6) as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            storage_format = "gzip_full_v1"
        else:
            final_path = directory / f"step_{self.state.global_step:03d}.xor_from_{previous_step:03d}.gz"
            temp_path = directory / f".{final_path.name}.tmp"
            with raw_path.open("rb") as current, previous_raw.open("rb") as previous, gzip.open(
                temp_path, "wb", compresslevel=6
            ) as output:
                bytes_remaining = max(raw_path.stat().st_size, previous_raw.stat().st_size)
                while bytes_remaining:
                    chunk_size = min(8 * 1024 * 1024, bytes_remaining)
                    current_chunk = current.read(chunk_size)
                    previous_chunk = previous.read(chunk_size)
                    if len(current_chunk) < chunk_size:
                        current_chunk += bytes(chunk_size - len(current_chunk))
                    if len(previous_chunk) < chunk_size:
                        previous_chunk += bytes(chunk_size - len(previous_chunk))
                    xor = np.bitwise_xor(
                        np.frombuffer(current_chunk, dtype=np.uint8),
                        np.frombuffer(previous_chunk, dtype=np.uint8),
                    )
                    output.write(xor.tobytes())
                    bytes_remaining -= chunk_size
            storage_format = "gzip_xor_delta_v1"
        if not temp_path.exists() or temp_path.stat().st_size == 0:
            raise RuntimeError("Packed checkpoint validation failed")
        os.replace(temp_path, final_path)
        packed_digest = self._sha256_file(final_path)
        if previous_raw is not None and previous_raw.exists():
            previous_raw.unlink()
        self._experiment_previous_checkpoint_raw = raw_path
        self._experiment_previous_checkpoint_step = int(self.state.global_step)
        manifest_record = {
            "record_type": "checkpoint",
            "global_step": int(self.state.global_step),
            "path": str(final_path.resolve()),
            "sha256": packed_digest,
            "raw_sha256": raw_digest,
            "bytes": int(final_path.stat().st_size),
            "raw_bytes": int(raw_path.stat().st_size),
            "storage_format": storage_format,
            "base_step": previous_step,
            "epoch": int(epoch),
            "physical_batches_completed_in_epoch": int(physical_batches_completed_in_epoch),
            "active_rank": payload["active_rank"],
            "accountant": self._accountant_snapshot(privacy_engine),
            "atomic_write": True,
            "roundtrip_payload_loaded": True,
        }
        self._append_transition_log(manifest_record)
        logger.info("Experiment checkpoint: %s", json.dumps(manifest_record, sort_keys=True))

    def _cleanup_experiment_checkpoint_raw(self):
        raw_path = getattr(self, "_experiment_previous_checkpoint_raw", None)
        if raw_path is not None and raw_path.exists():
            raw_path.unlink()
        self._experiment_previous_checkpoint_raw = None

    def _append_transition_log(self, record):
        if self.args.transition_log_path in (None, "", "disabled"):
            return
        path = Path(self.args.transition_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as output:
            output.write(json.dumps(record, sort_keys=True) + "\n")

    def _append_privacy_trace(self, record):
        if self.args.privacy_trace_path in (None, "", "disabled"):
            return
        path = Path(self.args.privacy_trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as output:
            output.write(json.dumps(record, sort_keys=True) + "\n")

    def _log_privacy_microbatch_trace(self, optimizer, privacy_engine):
        event = getattr(optimizer, "last_privacy_trace_event", None)
        if event is None:
            return
        # Keep the first two logical accumulation windows for microbatch-shape
        # auditing, then retain every actual private update.  The old hard cap
        # at 32 hid accountant/noise events after step 2 when accumulation=16.
        if event["microbatch_index"] > 32 and not event["optimizer_update"]:
            return
        record = {
            "record_type": "privacy_microbatch",
            "global_step_after": int(self.state.global_step),
            "physical_batch_size": int(self.args.per_device_train_batch_size),
            "gradient_accumulation_steps": int(self.args.gradient_accumulation_steps),
            "physical_sample_rate": float(optimizer.physical_sample_rate),
            "logical_sample_rate": float(optimizer.accountant_sample_rate),
            "noise_injection_count_total": int(optimizer.noise_injection_count),
            "accountant": self._accountant_snapshot(privacy_engine),
            **event,
        }
        self._append_privacy_trace(record)

    @staticmethod
    def _accountant_snapshot(privacy_engine):
        history = [list(entry) for entry in privacy_engine.accountant.history]
        return {
            "mechanism": privacy_engine.accountant.mechanism(),
            "history": history,
            "steps": sum(int(entry[2]) for entry in history),
        }

    @staticmethod
    def _scheduler_snapshot(scheduler):
        return {
            "last_epoch": int(scheduler.last_epoch),
            "step_count": int(getattr(scheduler, "_step_count", -1)),
            "last_lr": [float(value) for value in scheduler.get_last_lr()],
        }

    def _projected_state_summary(self, optimizer):
        original = optimizer.original_optimizer
        key_counts = {"projector": 0, "exp_avg": 0, "exp_avg_sq": 0, "step": 0}
        element_counts = {"exp_avg": 0, "exp_avg_sq": 0}
        norm_sq = {"exp_avg": 0.0, "exp_avg_sq": 0.0}
        steps = []
        state_objects = 0
        projected_parameters = 0
        projector_ids = []
        projector_ranks = []
        projector_seeds = []
        canonical_prefix_hashes = []
        nested_flags = []
        max_ranks = []
        scale_modes = []
        reference_ranks = []
        for group in original.param_groups:
            if "rank" not in group:
                continue
            for parameter in group["params"]:
                projected_parameters += 1
                state = original.state[parameter]
                if state:
                    state_objects += 1
                for key in key_counts:
                    if key in state:
                        key_counts[key] += 1
                for key in ("exp_avg", "exp_avg_sq"):
                    tensor = state.get(key)
                    if tensor is not None:
                        element_counts[key] += tensor.numel()
                        norm_sq[key] += float(torch.sum(tensor.float() ** 2).item())
                if "step" in state:
                    value = state["step"]
                    steps.append(int(value.item()) if torch.is_tensor(value) else int(value))
                projector = state.get("projector")
                if projector is not None:
                    projector_ids.append(id(projector))
                    projector_ranks.append(int(projector.rank))
                    projector_seeds.append(int(projector.seed))
                    nested_flags.append(bool(getattr(projector, "nested", False)))
                    max_ranks.append(int(getattr(projector, "max_rank", projector.rank)))
                    scale_modes.append(projector.projection_scale_mode)
                    reference_ranks.append(projector.projection_reference_rank)
                    if getattr(projector, "canonical_prefix_sha256", None):
                        canonical_prefix_hashes.append(projector.canonical_prefix_sha256)
        seed_payload = ",".join(str(seed) for seed in projector_seeds).encode("ascii")
        prefix_payload = ",".join(canonical_prefix_hashes).encode("ascii")
        return {
            "projected_parameters": projected_parameters,
            "state_objects": state_objects,
            "key_counts": key_counts,
            "element_counts": element_counts,
            "l2_norms": {
                "exp_avg": math.sqrt(norm_sq["exp_avg"]),
                "exp_avg_sq": math.sqrt(norm_sq["exp_avg_sq"]),
            },
            "step_min": min(steps) if steps else None,
            "step_max": max(steps) if steps else None,
            "projector_ids": projector_ids,
            "projector_ranks": projector_ranks,
            "projector_seed_sha256": hashlib.sha256(seed_payload).hexdigest(),
            "projector_seed_count": len(projector_seeds),
            "nested_projectors": sum(nested_flags),
            "projector_max_ranks": max_ranks,
            "projection_scale_modes": scale_modes,
            "projection_reference_ranks": reference_ranks,
            "canonical_prefix_count": len(canonical_prefix_hashes),
            "canonical_prefix_sha256": (
                hashlib.sha256(prefix_payload).hexdigest()
                if canonical_prefix_hashes
                else None
            ),
        }

    def _validate_nested_projectors(self, optimizer):
        records = []
        for manifest_record in self.dpgrape_projected_manifest:
            parameter = manifest_record["parameter"]
            projector = optimizer.original_optimizer.state[parameter]["projector"]
            result = projector.validate_nested_prefixes(
                tuple(parameter.shape), parameter.dtype, parameter.device
            )
            records.append(
                {
                    "parameter_name": manifest_record["parameter_name"],
                    **result,
                }
            )
        expected = len(self.dpgrape_projected_manifest)
        if len(records) != expected:
            raise RuntimeError(
                f"Nested projector validation covered {len(records)} parameters, expected {expected}"
            )
        payload = ",".join(
            record["canonical_prefix_sha256"] for record in records
        ).encode("ascii")
        summary = {
            "projected_parameters": len(records),
            "prefix_24_to_16_valid": all(
                record["prefix_24_to_16_valid"] for record in records
            ),
            "prefix_16_to_8_valid": all(
                record["prefix_16_to_8_valid"] for record in records
            ),
            "prefix_8_to_4_valid": all(
                record["prefix_8_to_4_valid"] for record in records
            ),
            "prefix_4_to_2_valid": all(
                record["prefix_4_to_2_valid"] for record in records
            ),
            "prefix_2_to_1_valid": all(
                record["prefix_2_to_1_valid"] for record in records
            ),
            "canonical_prefix_sha256": hashlib.sha256(payload).hexdigest(),
            "records": records,
            "projection_scale_mode": records[0]["projection_scale_mode"],
            "projection_reference_rank": records[0]["projection_reference_rank"],
        }
        self._nested_prefix_validation = summary
        self._append_transition_log(
            {"record_type": "nested_prefix_validation", **summary}
        )
        return summary

    @staticmethod
    def _tensor_sha256(tensor):
        return hashlib.sha256(
            tensor.detach().cpu().contiguous().numpy().tobytes()
        ).hexdigest()

    def _projected_moment_fingerprint(self, optimizer):
        digest = hashlib.sha256()
        count = 0
        for group in optimizer.original_optimizer.param_groups:
            if "rank" not in group:
                continue
            for parameter in group["params"]:
                state = optimizer.original_optimizer.state[parameter]
                for key in ("exp_avg", "exp_avg_sq"):
                    tensor = state[key]
                    digest.update(key.encode("ascii"))
                    digest.update(str(tuple(tensor.shape)).encode("ascii"))
                    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
                digest.update(str(int(state["step"])).encode("ascii"))
                count += 1
        return {"sha256": digest.hexdigest(), "parameters": count}

    @staticmethod
    def _transport_rank_tensor(tensor, old_rank, new_rank, scale):
        axes = [axis for axis, size in enumerate(tensor.shape) if size == old_rank]
        if len(axes) != 1:
            raise RuntimeError(
                f"Cannot uniquely identify rank axis in shape={tuple(tensor.shape)}, "
                f"old_rank={old_rank}, axes={axes}"
            )
        axis = axes[0]
        overlap = min(old_rank, new_rank)
        old_overlap = tensor.narrow(axis, 0, overlap)
        expected_overlap = old_overlap * scale
        new_shape = list(tensor.shape)
        new_shape[axis] = new_rank
        transported = torch.zeros(new_shape, dtype=tensor.dtype, device=tensor.device)
        transported.narrow(axis, 0, overlap).copy_(expected_overlap)
        actual_overlap = transported.narrow(axis, 0, overlap)
        if not torch.equal(actual_overlap, expected_overlap):
            raise RuntimeError("Overlapping rank-state transport is not exact")
        if new_rank > old_rank:
            tail = transported.narrow(axis, old_rank, new_rank - old_rank)
            new_dims_zero = int(torch.count_nonzero(tail).item()) == 0
        else:
            new_dims_zero = None
        return transported, {
            "rank_axis": axis,
            "old_shape": list(tensor.shape),
            "new_shape": list(transported.shape),
            "overlap_before_l2": float(torch.linalg.vector_norm(old_overlap.float()).item()),
            "overlap_theory_l2": float(torch.linalg.vector_norm(expected_overlap.float()).item()),
            "overlap_actual_l2": float(torch.linalg.vector_norm(actual_overlap.float()).item()),
            "max_abs_error": float(
                torch.max(torch.abs(actual_overlap - expected_overlap)).item()
            ),
            "new_dims_zero": new_dims_zero,
        }

    @classmethod
    def _transport_expansion_tensor(
        cls, tensor, old_rank, new_rank, state_key, strategy
    ):
        """Transport one expanding Adam state tensor under experiment 4.2."""
        if new_rank <= old_rank:
            raise RuntimeError("Expansion-state transport requires new_rank > old_rank")
        if strategy not in ("zero_pad", "vmean_warmstart", "newcoord_ramp10"):
            raise ValueError(f"Unsupported expansion strategy {strategy!r}")
        transported, record = cls._transport_rank_tensor(
            tensor, old_rank, new_rank, 1.0
        )
        axis = record["rank_axis"]
        old_values = tensor.narrow(axis, 0, old_rank)
        new_values = transported.narrow(axis, old_rank, new_rank - old_rank)
        initialization = "zero"
        if state_key in ("exp_avg_sq", "max_exp_avg_sq") and strategy == "vmean_warmstart":
            rank_mean = old_values.mean(dim=axis, keepdim=True)
            new_values.copy_(
                rank_mean.expand_as(new_values)
            )
            initialization = "old_rank_axis_mean_broadcast"
        overlap = transported.narrow(axis, 0, old_rank)
        if not torch.equal(overlap, old_values):
            raise RuntimeError("Expansion transport changed overlapping state")
        if state_key == "exp_avg" and int(torch.count_nonzero(new_values).item()) != 0:
            raise RuntimeError("New first-moment coordinates are not zero")
        if state_key in ("exp_avg_sq", "max_exp_avg_sq"):
            if not bool(torch.all(torch.isfinite(new_values))):
                raise RuntimeError("Expanded second-moment state is not finite")
            if bool(torch.any(new_values < 0)):
                raise RuntimeError("Expanded second-moment state contains negatives")
        record.update(
            {
                "state_key": state_key,
                "initialization": initialization,
                "old_values_mean": float(old_values.float().mean().item()),
                "old_values_min": float(old_values.float().min().item()),
                "old_values_max": float(old_values.float().max().item()),
                "old_values_l2": float(torch.linalg.vector_norm(old_values.float()).item()),
                "new_values_mean": float(new_values.float().mean().item()),
                "new_values_min": float(new_values.float().min().item()),
                "new_values_max": float(new_values.float().max().item()),
                "new_values_l2": float(torch.linalg.vector_norm(new_values.float()).item()),
                "new_values_zero": int(torch.count_nonzero(new_values).item()) == 0,
                "new_values_finite": bool(torch.all(torch.isfinite(new_values))),
                "new_values_nonnegative": (
                    bool(torch.all(new_values >= 0))
                    if state_key in ("exp_avg_sq", "max_exp_avg_sq")
                    else None
                ),
            }
        )
        return transported, record

    def _nonprojected_state_fingerprint(self, optimizer):
        rows = []
        original = optimizer.original_optimizer
        for group_index, group in enumerate(original.param_groups):
            if "rank" in group:
                continue
            for parameter_index, parameter in enumerate(group["params"]):
                state = original.state[parameter]
                for key in sorted(state):
                    value = state[key]
                    if torch.is_tensor(value):
                        rows.append(
                            (
                                group_index,
                                parameter_index,
                                key,
                                tuple(value.shape),
                                str(value.dtype),
                                value.numel(),
                                float(value.float().sum().item()),
                                float(torch.linalg.vector_norm(value.float()).item()),
                                int(value._version),
                            )
                        )
                    elif isinstance(value, (int, float, bool, str)):
                        rows.append((group_index, parameter_index, key, value))
        payload = repr(rows).encode("utf-8")
        return {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "entries": len(rows),
        }

    def _perform_nested_rank_transition(
        self, model, optimizer, scheduler, privacy_engine
    ):
        if self._rank_transition_count != 0:
            raise RuntimeError("Nested rank transition attempted more than once")
        spec = self._rank_schedule_spec()
        if (
            spec is None
            or not spec["nested"]
            or self.state.global_step != self.args.switch_step
        ):
            raise RuntimeError("Nested transition called outside its registered switch point")

        torch.cuda.synchronize()
        transition_start = time.time()
        phase1_end = transition_start
        phase1_peak_allocated = torch.cuda.max_memory_allocated()
        phase1_peak_reserved = torch.cuda.max_memory_reserved()
        before = self._projected_state_summary(optimizer)
        moments_before = self._projected_moment_fingerprint(optimizer)
        nonprojected_before = self._nonprojected_state_fingerprint(optimizer)
        scheduler_before = self._scheduler_snapshot(scheduler)
        accountant_before = self._accountant_snapshot(privacy_engine)
        old_rank = spec["phase1_rank"]
        new_rank = spec["phase2_rank"]
        fixed_reference = spec["scale_mode"] == "fixed_reference"
        expansion_strategy = spec["expansion_state_strategy"]
        if set(before["projector_ranks"]) != {old_rank}:
            raise RuntimeError("Unexpected nested phase-1 projector rank")
        if before["nested_projectors"] != 72 or before["canonical_prefix_count"] != 72:
            raise RuntimeError("Nested projector evidence is incomplete")
        if accountant_before["steps"] != self.args.switch_step:
            raise RuntimeError("Accountant is not at nested switch step")
        for parameter in optimizer.params:
            if (
                parameter.grad is not None
                or parameter.proj_grad is not None
                or parameter.summed_grad is not None
            ):
                raise RuntimeError("Nested transition encountered uncleared gradients")

        manifest_names = {
            id(record["parameter"]): record["parameter_name"]
            for record in self.dpgrape_projected_manifest
        }
        torch.cuda.reset_peak_memory_stats()
        transport_records = []
        projector_ids_before = []
        for group in optimizer.original_optimizer.param_groups:
            if "rank" not in group:
                continue
            if int(group["rank"]) != old_rank:
                raise RuntimeError("Projected group rank does not match nested phase 1")
            for parameter in group["params"]:
                state = optimizer.original_optimizer.state[parameter]
                projector = state["projector"]
                projector_ids_before.append(id(projector))
                if projector.rank != old_rank or projector.max_rank != 24:
                    raise RuntimeError("Projector active/max rank mismatch before transport")
                step_before = int(state["step"])
                record = {
                    "parameter_name": manifest_names[id(parameter)],
                    "old_rank": old_rank,
                    "new_rank": new_rank,
                    "projector_id_before": id(projector),
                    "prefix_sha256_before": projector.canonical_prefix_sha256,
                    "step_before": step_before,
                }
                if old_rank == new_rank:
                    record.update(
                        {
                            "exp_avg": {
                                "old_shape": list(state["exp_avg"].shape),
                                "new_shape": list(state["exp_avg"].shape),
                                "max_abs_error": 0.0,
                                "new_dims_zero": None,
                            },
                            "exp_avg_sq": {
                                "old_shape": list(state["exp_avg_sq"].shape),
                                "new_shape": list(state["exp_avg_sq"].shape),
                                "max_abs_error": 0.0,
                                "new_dims_zero": None,
                            },
                            "moment_scale": 1.0,
                            "second_moment_scale": 1.0,
                        }
                    )
                else:
                    alpha = 1.0 if fixed_reference else old_rank / new_rank
                    experiment42_expansion = bool(
                        fixed_reference and old_rank == 8 and new_rank == 24
                    )
                    if experiment42_expansion:
                        new_exp_avg, exp_avg_record = self._transport_expansion_tensor(
                            state["exp_avg"],
                            old_rank,
                            new_rank,
                            "exp_avg",
                            expansion_strategy,
                        )
                        new_exp_avg_sq, exp_avg_sq_record = self._transport_expansion_tensor(
                            state["exp_avg_sq"],
                            old_rank,
                            new_rank,
                            "exp_avg_sq",
                            expansion_strategy,
                        )
                    else:
                        new_exp_avg, exp_avg_record = self._transport_rank_tensor(
                            state["exp_avg"], old_rank, new_rank, alpha
                        )
                        new_exp_avg_sq, exp_avg_sq_record = self._transport_rank_tensor(
                            state["exp_avg_sq"], old_rank, new_rank, alpha ** 2
                        )
                    state["exp_avg"] = new_exp_avg
                    state["exp_avg_sq"] = new_exp_avg_sq
                    max_exp_avg_sq_record = None
                    if "max_exp_avg_sq" in state:
                        if experiment42_expansion:
                            state["max_exp_avg_sq"], max_exp_avg_sq_record = (
                                self._transport_expansion_tensor(
                                    state["max_exp_avg_sq"],
                                    old_rank,
                                    new_rank,
                                    "max_exp_avg_sq",
                                    expansion_strategy,
                                )
                            )
                        else:
                            state["max_exp_avg_sq"], max_exp_avg_sq_record = (
                                self._transport_rank_tensor(
                                    state["max_exp_avg_sq"],
                                    old_rank,
                                    new_rank,
                                    alpha ** 2,
                                )
                            )
                    record.update(
                        {
                            "exp_avg": exp_avg_record,
                            "exp_avg_sq": exp_avg_sq_record,
                            "moment_scale": alpha,
                            "second_moment_scale": alpha ** 2,
                            "expansion_state_strategy": expansion_strategy,
                            "max_exp_avg_sq": max_exp_avg_sq_record,
                            "amsgrad_handling": (
                                "transported"
                                if max_exp_avg_sq_record is not None
                                else "N/A_not_present"
                            ),
                            "transport_mode": (
                                f"expansion_{expansion_strategy}"
                                if experiment42_expansion
                                else "slice_pad_no_rescale"
                                if fixed_reference
                                else "rank_rescaled_slice_pad"
                            ),
                        }
                    )
                projector.set_active_rank(new_rank)
                if int(state["step"]) != step_before:
                    raise RuntimeError("Projected optimizer step changed during transport")
                record.update(
                    {
                        "step_after": int(state["step"]),
                        "projector_id_after": id(projector),
                        "prefix_sha256_after": projector.canonical_prefix_sha256,
                    }
                )
                transport_records.append(record)
            group["rank"] = new_rank

        if fixed_reference and old_rank == 8 and new_rank == 24:
            original_optimizer = optimizer.original_optimizer
            original_optimizer.expansion_state_strategy = expansion_strategy
            original_optimizer.expansion_old_rank = old_rank
            original_optimizer.expansion_new_rank = new_rank
            original_optimizer.expansion_switch_step = self.args.switch_step

        after = self._projected_state_summary(optimizer)
        moments_after = self._projected_moment_fingerprint(optimizer)
        nonprojected_after = self._nonprojected_state_fingerprint(optimizer)
        scheduler_after = self._scheduler_snapshot(scheduler)
        accountant_after = self._accountant_snapshot(privacy_engine)
        projector_ids_after = after["projector_ids"]
        model_projectors = []
        module_index = 0
        for module_name, module in model.iterate_submodules_with_names(model._module):
            if not has_trainable_params(module):
                continue
            if isinstance(module, nn.Linear) and not any(
                key in module_name for key in model.skip_proj_module_names
            ):
                model_projectors.append(model.projectors[module_index])
            module_index += 1
        optimizer_projectors = []
        for group in optimizer.original_optimizer.param_groups:
            if "rank" in group:
                optimizer_projectors.extend(
                    optimizer.original_optimizer.state[parameter]["projector"]
                    for parameter in group["params"]
                )
        if len(transport_records) != 72:
            raise RuntimeError("Nested transition did not cover 72 projected parameters")
        if projector_ids_before != projector_ids_after:
            raise RuntimeError("Nested transition changed projector object identity")
        if len(model_projectors) != 72 or any(
            model_projector is not optimizer_projector
            for model_projector, optimizer_projector in zip(
                model_projectors, optimizer_projectors
            )
        ):
            raise RuntimeError("Nested transition broke model/optimizer projector references")
        if set(after["projector_ranks"]) != {new_rank}:
            raise RuntimeError("Nested phase-2 projector ranks are incorrect")
        if before["projector_seed_sha256"] != after["projector_seed_sha256"]:
            raise RuntimeError("Nested transition changed projector seeds")
        if before["canonical_prefix_sha256"] != after["canonical_prefix_sha256"]:
            raise RuntimeError("Nested transition changed canonical directions")
        if old_rank == new_rank and moments_before != moments_after:
            raise RuntimeError("Fixed nested transition modified projected moments")
        if nonprojected_before != nonprojected_after:
            raise RuntimeError("Nested transition changed nonprojected optimizer state")
        if scheduler_before != scheduler_after or accountant_before != accountant_after:
            raise RuntimeError("Nested transition broke scheduler/accountant continuity")
        if any(record["step_before"] != record["step_after"] for record in transport_records):
            raise RuntimeError("Nested transition reset one or more optimizer steps")
        if fixed_reference and any(
            record["moment_scale"] != 1.0
            or record["second_moment_scale"] != 1.0
            for record in transport_records
        ):
            raise RuntimeError("Fixed-reference transition entered a rank-rescaling path")
        if fixed_reference and old_rank == 8 and new_rank == 24:
            if any(
                record["exp_avg"]["new_values_zero"] is not True
                or record["exp_avg"]["max_abs_error"] != 0.0
                or record["exp_avg_sq"]["max_abs_error"] != 0.0
                for record in transport_records
            ):
                raise RuntimeError("Experiment 4.2 expansion-state contract failed")
            if expansion_strategy == "vmean_warmstart" and any(
                record["exp_avg_sq"]["initialization"]
                != "old_rank_axis_mean_broadcast"
                or record["exp_avg_sq"]["new_values_zero"]
                for record in transport_records
            ):
                raise RuntimeError("VMEAN second-moment warm-start contract failed")

        torch.cuda.synchronize()
        transition_end = time.time()
        transition_peak_allocated = torch.cuda.max_memory_allocated()
        transition_peak_reserved = torch.cuda.max_memory_reserved()
        self._rank_transition_count += 1
        self._phase_diagnostics = {
            "phase1_start_unix": self._phase1_start_time,
            "phase1_end_unix": phase1_end,
            "phase1_wall_seconds": phase1_end - self._phase1_start_time,
            "phase1_peak_allocated": phase1_peak_allocated,
            "phase1_peak_reserved": phase1_peak_reserved,
            "transition_start_unix": transition_start,
            "transition_end_unix": transition_end,
            "transition_wall_seconds": transition_end - transition_start,
            "transition_peak_allocated": transition_peak_allocated,
            "transition_peak_reserved": transition_peak_reserved,
        }
        record = {
            "record_type": "nested_transition",
            "schedule": spec["schedule"],
            "global_step": self.state.global_step,
            "old_rank": old_rank,
            "new_rank": new_rank,
            "projection_scale_mode": spec["scale_mode"],
            "projection_reference_rank": spec["reference_rank"],
            "expansion_state_strategy": expansion_strategy,
            "projectors_rebuilt": 0,
            "projector_identity_changes": 0,
            "hooks_reregistered": False,
            "model_optimizer_projector_references": len(model_projectors),
            "before": before,
            "after": after,
            "moments_before": moments_before,
            "moments_after": moments_after,
            "nonprojected_before": nonprojected_before,
            "nonprojected_after": nonprojected_after,
            "scheduler_before": scheduler_before,
            "scheduler_after": scheduler_after,
            "accountant_before": accountant_before,
            "accountant_after": accountant_after,
            "transport_records": transport_records,
            **self._phase_diagnostics,
        }
        self._append_transition_log(record)
        logger.info("DP-GRAPE nested rank transition: %s", json.dumps(record, sort_keys=True))
        torch.cuda.reset_peak_memory_stats()
        self._phase2_start_time = time.time()

    def _perform_rank_transition(self, model, optimizer, scheduler, privacy_engine):
        if self._rank_transition_count != 0:
            raise RuntimeError("Two-stage rank transition attempted more than once")
        spec = self._rank_schedule_spec()
        if spec is None or self.state.global_step != self.args.switch_step:
            raise RuntimeError("Rank transition called outside the registered switch point")

        torch.cuda.synchronize()
        transition_start = time.time()
        phase1_peak_allocated = torch.cuda.max_memory_allocated()
        phase1_peak_reserved = torch.cuda.max_memory_reserved()
        phase1_end = transition_start
        before = self._projected_state_summary(optimizer)
        nonprojected_before = self._nonprojected_state_fingerprint(optimizer)
        scheduler_before = self._scheduler_snapshot(scheduler)
        accountant_before = self._accountant_snapshot(privacy_engine)
        old_projector_ids = set(before["projector_ids"])
        old_ranks = set(before["projector_ranks"])
        if old_ranks != {spec["phase1_rank"]}:
            raise RuntimeError(f"Unexpected phase-1 projector ranks: {sorted(old_ranks)}")
        if accountant_before["steps"] != self.args.switch_step:
            raise RuntimeError(
                f"Accountant is not at switch step: {accountant_before['steps']}"
            )

        for parameter in optimizer.params:
            if parameter.grad is not None or parameter.proj_grad is not None or parameter.summed_grad is not None:
                raise RuntimeError("Transition encountered uncleared gradient state")

        torch.cuda.reset_peak_memory_stats()
        reset_state_objects = 0
        for group in optimizer.original_optimizer.param_groups:
            if "rank" not in group:
                continue
            group["rank"] = spec["phase2_rank"]
            for parameter in group["params"]:
                state = optimizer.original_optimizer.state[parameter]
                reset_state_objects += int(any(key in state for key in ("exp_avg", "exp_avg_sq", "step")))
                for key in ("projector", "exp_avg", "exp_avg_sq", "step"):
                    state.pop(key, None)

        optimizer.update_projectors("gaussian")
        model.update_projectors(optimizer)
        # Backward hooks capture the projector object at registration time, so a
        # projector replacement must be followed by the same hook re-registration
        # used during initial DP-GRAPE setup.
        model.remove_hooks(keep_ddp_hooks=True)
        model.add_hooks()
        self._log_dpgrape_projector_seed_state(
            optimizer, refresh_global_step=self.state.global_step
        )
        logger.info("DP-GRAPE projector refresh at global_step=%d", self.state.global_step)

        after = self._projected_state_summary(optimizer)
        nonprojected_after = self._nonprojected_state_fingerprint(optimizer)
        scheduler_after = self._scheduler_snapshot(scheduler)
        accountant_after = self._accountant_snapshot(privacy_engine)
        new_projector_ids = set(after["projector_ids"])

        if after["projected_parameters"] != 72 or after["projector_seed_count"] != 72:
            raise RuntimeError("Transition did not rebuild exactly 72 projectors")
        if set(after["projector_ranks"]) != {spec["phase2_rank"]}:
            raise RuntimeError("Transition projector ranks do not match phase 2")
        if old_projector_ids & new_projector_ids:
            raise RuntimeError("Transition reused one or more old projector objects")
        if after["key_counts"]["exp_avg"] or after["key_counts"]["exp_avg_sq"] or after["key_counts"]["step"]:
            raise RuntimeError("Projected Adam moments or steps survived transition")
        if nonprojected_before != nonprojected_after:
            raise RuntimeError("Nonprojected optimizer state changed during transition")
        if scheduler_before != scheduler_after:
            raise RuntimeError("LR scheduler changed during transition")
        if accountant_before != accountant_after:
            raise RuntimeError("Privacy accountant changed during transition")
        if self.state.global_step != self.args.switch_step:
            raise RuntimeError("Global step changed during transition")

        model_projectors = []
        module_index = 0
        for module_name, module in model.iterate_submodules_with_names(model._module):
            if not has_trainable_params(module):
                continue
            if isinstance(module, nn.Linear) and not any(
                key in module_name for key in model.skip_proj_module_names
            ):
                model_projectors.append(model.projectors[module_index])
            module_index += 1
        optimizer_projectors = []
        for group in optimizer.original_optimizer.param_groups:
            if "rank" in group:
                optimizer_projectors.extend(
                    optimizer.original_optimizer.state[parameter]["projector"]
                    for parameter in group["params"]
                )
        if len(model_projectors) != 72 or any(
            model_projector is not optimizer_projector
            for model_projector, optimizer_projector in zip(model_projectors, optimizer_projectors)
        ):
            raise RuntimeError("Model/projector order mismatch after transition")

        torch.cuda.synchronize()
        transition_end = time.time()
        transition_peak_allocated = torch.cuda.max_memory_allocated()
        transition_peak_reserved = torch.cuda.max_memory_reserved()
        self._rank_transition_count += 1
        self._phase_diagnostics = {
            "phase1_start_unix": self._phase1_start_time,
            "phase1_end_unix": phase1_end,
            "phase1_wall_seconds": phase1_end - self._phase1_start_time,
            "phase1_peak_allocated": phase1_peak_allocated,
            "phase1_peak_reserved": phase1_peak_reserved,
            "transition_start_unix": transition_start,
            "transition_end_unix": transition_end,
            "transition_wall_seconds": transition_end - transition_start,
            "transition_peak_allocated": transition_peak_allocated,
            "transition_peak_reserved": transition_peak_reserved,
        }
        record = {
            "record_type": "transition",
            "schedule": spec["schedule"],
            "global_step": self.state.global_step,
            "old_rank": spec["phase1_rank"],
            "new_rank": spec["phase2_rank"],
            "reset_state_objects": reset_state_objects,
            "rebuilt_projectors": len(new_projector_ids),
            "projector_identity_changes": len(old_projector_ids - new_projector_ids),
            "before": before,
            "after": after,
            "nonprojected_before": nonprojected_before,
            "nonprojected_after": nonprojected_after,
            "scheduler_before": scheduler_before,
            "scheduler_after": scheduler_after,
            "accountant_before": accountant_before,
            "accountant_after": accountant_after,
            **self._phase_diagnostics,
        }
        self._append_transition_log(record)
        logger.info("DP-GRAPE rank transition: %s", json.dumps(record, sort_keys=True))
        torch.cuda.reset_peak_memory_stats()
        self._phase2_start_time = time.time()

    def _finalize_phase_diagnostics(self, privacy_engine):
        spec = self._rank_schedule_spec()
        if spec is None:
            return
        expected_transitions = 0 if spec["fixed_schedule"] else 1
        if self._rank_transition_count != expected_transitions:
            raise RuntimeError(
                f"Expected {expected_transitions} rank transitions, got {self._rank_transition_count}"
            )
        if spec["fixed_schedule"]:
            torch.cuda.synchronize()
            end_time = time.time()
            record = {
                "record_type": "phase_summary",
                "schedule": self.args.rank_schedule,
                "global_step": self.state.global_step,
                "fixed_schedule": True,
                "run_start_unix": self._phase1_start_time,
                "run_end_unix": end_time,
                "run_wall_seconds": end_time - self._phase1_start_time,
                "run_peak_allocated": torch.cuda.max_memory_allocated(),
                "run_peak_reserved": torch.cuda.max_memory_reserved(),
                "accountant_final": self._accountant_snapshot(privacy_engine),
                "first_batch_identity_sha256": self._experiment_first_batch_identity_sha256,
                "data_loader_order_sha256": self._experiment_data_order_hasher.hexdigest(),
                "physical_batch_count": self._experiment_physical_batch_count,
                "dp_noise_initial_state_sha256": self._experiment_noise_initial_state_sha256,
            }
            expected_accountant_steps = (
                0 if getattr(self.args, "tail_mechanism_non_private", False)
                else self.state.global_step
            )
            if record["accountant_final"]["steps"] != expected_accountant_steps:
                raise RuntimeError("Final accountant step count does not match global step")
            self._append_transition_log(record)
            logger.info("DP-GRAPE fixed phase summary: %s", json.dumps(record, sort_keys=True))
            self._cleanup_experiment_checkpoint_raw()
            return
        torch.cuda.synchronize()
        phase2_end = time.time()
        phase2_peak_allocated = torch.cuda.max_memory_allocated()
        phase2_peak_reserved = torch.cuda.max_memory_reserved()
        record = {
            "record_type": "phase_summary",
            "schedule": self.args.rank_schedule,
            "global_step": self.state.global_step,
            **self._phase_diagnostics,
            "phase2_start_unix": self._phase2_start_time,
            "phase2_end_unix": phase2_end,
            "phase2_wall_seconds": phase2_end - self._phase2_start_time,
            "phase2_peak_allocated": phase2_peak_allocated,
            "phase2_peak_reserved": phase2_peak_reserved,
            "run_peak_allocated": max(
                self._phase_diagnostics["phase1_peak_allocated"],
                self._phase_diagnostics["transition_peak_allocated"],
                phase2_peak_allocated,
            ),
            "run_peak_reserved": max(
                self._phase_diagnostics["phase1_peak_reserved"],
                self._phase_diagnostics["transition_peak_reserved"],
                phase2_peak_reserved,
            ),
            "accountant_final": self._accountant_snapshot(privacy_engine),
        }
        expected_accountant_steps = (
            0 if getattr(self.args, "tail_mechanism_non_private", False)
            else self.state.global_step
        )
        if record["accountant_final"]["steps"] != expected_accountant_steps:
            raise RuntimeError("Final accountant step count does not match global step")
        self._append_transition_log(record)
        logger.info("DP-GRAPE phase summary: %s", json.dumps(record, sort_keys=True))
        self._cleanup_experiment_checkpoint_raw()

    def _log_experiment_step_diagnostic(self, optimizer, logical_step_loss):
        target_steps = {50, 90, 99, 100, 101, 102, 105, 110, 150, 200}
        if self._rank_schedule_spec() is None or self.state.global_step not in target_steps:
            return
        original = optimizer.original_optimizer
        ranks = sorted(
            {
                int(group["rank"])
                for group in original.param_groups
                if "rank" in group
            }
        )
        record = {
            "record_type": "step_diagnostic",
            "schedule": self.args.rank_schedule,
            "global_step": self.state.global_step,
            "active_ranks": ranks,
            "optimizer_step_train_loss": float(logical_step_loss.item()),
            "noisy_projected_grad_l2": (
                original.last_noisy_projected_grad_l2
                if self.state.global_step in {99, 100, 101, 102}
                else None
            ),
            "projected_parameter_update_l2": (
                original.last_projected_parameter_update_l2
                if self.state.global_step in {99, 100, 101, 102}
                else None
            ),
            "diagnostic_projected_parameters": (
                original.last_diagnostic_projected_parameters
                if self.state.global_step in {99, 100, 101, 102}
                else None
            ),
        }
        if self.state.global_step in {99, 100, 101, 102}:
            record["projected_state"] = self._projected_state_summary(optimizer)
        self._append_transition_log(record)
        logger.info("DP-GRAPE step diagnostic: %s", json.dumps(record, sort_keys=True))

    @staticmethod
    def _trainable_parameter_signature(model):
        digest = hashlib.sha256()
        total_sum = 0.0
        total_l2_sq = 0.0
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            digest.update(name.encode("utf-8"))
            digest.update(str(tuple(parameter.shape)).encode("ascii"))
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
            total_sum += float(parameter.detach().float().sum().item())
            total_l2_sq += float(torch.sum(parameter.detach().float() ** 2).item())
        return {
            "parameter_sha256": digest.hexdigest(),
            "parameter_sum": total_sum,
            "parameter_l2": math.sqrt(total_l2_sq),
        }

    def _log_gradient_mechanism_diagnostic(
        self,
        model,
        optimizer,
        scheduler,
        privacy_engine,
        logical_step_loss,
        step_wall_seconds,
    ):
        if not self._gradient_diagnostics_enabled():
            return
        mechanism = optimizer.pop_mechanism_diagnostics()
        if mechanism is None:
            raise RuntimeError("Missing fixed-scale mechanism diagnostics")
        original = optimizer.original_optimizer
        ranks = sorted(
            int(group["rank"])
            for group in original.param_groups
            if "rank" in group
        )
        ranks = sorted(set(ranks))
        if len(ranks) != 1:
            raise RuntimeError(f"Expected one active diagnostic rank, got {ranks}")
        signature_step = bool(
            self.args.max_steps <= 20
            or 91 <= self.state.global_step <= 120
        )
        parameter_signature = (
            self._trainable_parameter_signature(model)
            if self.args.parameter_checksum_diagnostics and signature_step
            else {"parameter_sha256": "", "parameter_sum": "", "parameter_l2": ""}
        )
        expansion = {
            "expansion_strategy": self.args.expansion_state_strategy,
            "expansion_step": "",
            "expansion_alpha": "",
            "old_proposal_update_norm": "",
            "old_applied_update_norm": "",
            "new_proposal_update_norm": "",
            "new_applied_update_norm": "",
            "new_applied_proposal_ratio": "",
            "total_proposal_update_norm": "",
            "total_applied_update_norm": "",
            "q_new_applied": "",
            "old_m_before_norm": "",
            "old_m_after_norm": "",
            "old_v_before_norm": "",
            "old_v_after_norm": "",
            "new_m_before_norm": "",
            "new_m_after_norm": "",
            "new_v_before_norm": "",
            "new_v_after_norm": "",
            "parameter_update_match_max_abs_error": "",
            "expansion_diagnostic_projected_parameters": "",
        }
        if original.last_expansion_diagnostics is not None:
            expansion.update(original.last_expansion_diagnostics)
        projected_steps = {
            int(original.state[parameter]["step"])
            for group in original.param_groups
            if "rank" in group
            for parameter in group["params"]
        }
        if len(projected_steps) != 1:
            raise RuntimeError(f"Inconsistent projected optimizer steps: {projected_steps}")
        accountant = self._accountant_snapshot(privacy_engine)
        row = {
            "run_schedule": self.args.rank_schedule,
            "projection_scale_mode": self.args.projection_scale_mode,
            "projection_reference_rank": self.args.projection_reference_rank,
            "expansion_state_strategy": self.args.expansion_state_strategy,
            "global_step": self.state.global_step,
            "active_rank": ranks[0],
            "learning_rate": float(scheduler.get_last_lr()[0]),
            "optimizer_step": next(iter(projected_steps)),
            "scheduler_step": int(scheduler.last_epoch),
            "accountant_event_count": int(accountant["steps"]),
            **mechanism,
            "noisy_projected_grad_norm": original.last_noisy_projected_grad_l2,
            "active_moment_norm": original.last_active_moment_l2,
            "parameter_update_norm": original.last_projected_parameter_update_l2,
            "train_loss": float(logical_step_loss.item()),
            "step_wall_seconds": float(step_wall_seconds),
            "projected_parameter_count": original.last_diagnostic_projected_parameters,
            **expansion,
            **parameter_signature,
        }
        if row["sample_count"] != self.args.train_batch_size * self.args.gradient_accumulation_steps:
            raise RuntimeError(
                f"Unexpected diagnostic sample_count={row['sample_count']}"
            )
        if row["projected_parameter_count"] != 72:
            raise RuntimeError("Mechanism diagnostics did not cover 72 projected parameters")
        path = Path(self.args.gradient_diagnostics_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists()
        with path.open("a", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _validate_ultralow_rank_tensor_shapes(self, optimizer):
        """Record a read-only, first-step shape audit for the rank-1/2 runs."""
        if self.state.global_step != 0 or self.args.rank_schedule not in {
            "fixedscale_fixed1",
            "fixedscale_fixed2",
        }:
            return
        original = optimizer.original_optimizer
        manifest_names = {
            id(record["parameter"]): record["parameter_name"]
            for record in self.dpgrape_projected_manifest
        }
        records = []
        expected_rank = 1 if self.args.rank_schedule == "fixedscale_fixed1" else 2
        for group in original.param_groups:
            if "rank" not in group:
                continue
            if int(group["rank"]) != expected_rank:
                raise RuntimeError(
                    f"Ultra-low-rank shape audit saw group rank={group['rank']}, "
                    f"expected {expected_rank}"
                )
            for parameter in group["params"]:
                state = original.state[parameter]
                projected_grad = getattr(parameter, "proj_grad", None)
                if projected_grad is None:
                    raise RuntimeError("Projected gradient was cleared before shape audit")
                tensors = {
                    "projected_grad": projected_grad,
                    "exp_avg": state.get("exp_avg"),
                    "exp_avg_sq": state.get("exp_avg_sq"),
                }
                if any(tensor is None for tensor in tensors.values()):
                    raise RuntimeError("Missing projected gradient or Adam state in shape audit")
                for tensor_name, tensor in tensors.items():
                    if tensor.ndim != 2:
                        raise RuntimeError(
                            f"{tensor_name} was squeezed/broadcast to ndim={tensor.ndim}"
                        )
                    if sum(int(dim) == expected_rank for dim in tensor.shape) != 1:
                        raise RuntimeError(
                            f"{tensor_name} shape {tuple(tensor.shape)} has no unique "
                            f"rank axis {expected_rank}"
                        )
                    if not torch.isfinite(tensor).all().item():
                        raise RuntimeError(f"Non-finite values in {tensor_name}")
                normalized_grad_shape = tuple(
                    sorted(tuple(projected_grad.shape), reverse=True)
                )
                if tuple(state["exp_avg"].shape) != normalized_grad_shape:
                    raise RuntimeError(
                        "Adam exp_avg shape does not exactly match the normalized "
                        f"projected gradient: {tuple(state['exp_avg'].shape)} vs "
                        f"{normalized_grad_shape}"
                    )
                if tuple(state["exp_avg_sq"].shape) != normalized_grad_shape:
                    raise RuntimeError("Adam exp_avg_sq shape mismatch")
                projector = state.get("projector")
                if projector is None or int(projector.rank) != expected_rank:
                    raise RuntimeError("Missing projector or active-rank mismatch")
                if int(projector.max_rank) != 24:
                    raise RuntimeError("Unexpected canonical projector max_rank")
                if int(state.get("step", -1)) != 1:
                    raise RuntimeError("Adam state did not advance exactly once")
                records.append(
                    {
                        "parameter_name": manifest_names[id(parameter)],
                        "parameter_shape": list(parameter.shape),
                        "projected_grad_shape": list(projected_grad.shape),
                        "exp_avg_shape": list(state["exp_avg"].shape),
                        "exp_avg_sq_shape": list(state["exp_avg_sq"].shape),
                        "projector_rank": int(projector.rank),
                        "projector_max_rank": int(projector.max_rank),
                        "optimizer_step": int(state["step"]),
                    }
                )
        expected_objects = len(self.dpgrape_projected_manifest)
        if len(records) != expected_objects:
            raise RuntimeError(
                f"Ultra-low-rank shape audit covered {len(records)} tensors, "
                f"expected {expected_objects}"
            )
        self._append_transition_log(
            {
                "record_type": "ultralow_rank_shape_validation",
                "global_step": 1,
                "active_rank": expected_rank,
                "projected_objects": len(records),
                "all_tensors_2d": True,
                "unique_rank_axis": True,
                "all_finite": True,
                "no_broadcast_or_squeeze": True,
                "records": records,
            }
        )

    def _log_dpsafe_step_signal(
        self, optimizer, scheduler, privacy_engine, logical_step_loss, step_wall_seconds
    ):
        if not self._dpsafe_signals_enabled():
            return
        original = optimizer.original_optimizer
        signal = original.last_dpsafe_signals
        if signal is None or signal["projected_parameters"] != 72:
            raise RuntimeError("Missing or incomplete DP-safe signal aggregates")
        d8 = sum(
            int(group["rank"]) * max(parameter.shape)
            for group in original.param_groups
            if "rank" in group
            for parameter in group["params"]
        )
        divisor = float(optimizer.expected_batch_size * self.args.gradient_accumulation_steps)
        tau = float(optimizer.noise_multiplier * optimizer.max_grad_norm / divisor)
        row = {
            "train_seed": int(self.args.seed),
            "global_step": int(self.state.global_step),
            "active_rank": sorted(
                {int(group["rank"]) for group in original.param_groups if "rank" in group}
            )[0],
            "d_projected": int(d8),
            "tau": tau,
            "tau_sq": tau * tau,
            "noisy_grad_sq": signal["noisy_grad_sq"],
            "noisy_grad_norm": math.sqrt(signal["noisy_grad_sq"]),
            "previous_noisy_grad_sq": signal["previous_noisy_grad_sq"],
            "adjacent_noisy_grad_dot": signal["adjacent_noisy_grad_dot"],
            "has_previous": signal["has_previous"],
            "mhat_sq": signal["mhat_sq"],
            "vhat_sum": signal["vhat_sum"],
            "update_norm": original.last_projected_parameter_update_l2,
            "train_loss": float(logical_step_loss.item()),
            "learning_rate": float(scheduler.get_last_lr()[0]),
            "accountant_steps": self._accountant_snapshot(privacy_engine)["steps"],
            "step_wall_seconds": float(step_wall_seconds),
        }
        path = Path(self.args.dpsafe_signals_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists()
        with path.open("a", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _log_dpgrape_projector_seed_state(self, optimizer, refresh_global_step):
        """Log per-projector seeds from the dedicated experiment generator."""
        projector_seeds = []
        for group in optimizer.original_optimizer.param_groups:
            if "rank" not in group:
                continue
            for parameter in group["params"]:
                projector = optimizer.original_optimizer.state[parameter].get("projector")
                if projector is None or projector.seed is None:
                    raise RuntimeError("DP-GRAPE projector seed is unavailable")
                projector_seeds.append(int(projector.seed))
        seed_payload = ",".join(str(seed) for seed in projector_seeds).encode("ascii")
        if not projector_seeds:
            logger.info(
                "DP-GRAPE projector seed state: root_projector_seed=%d, "
                "source=dedicated_cpu_generator, refresh_global_step=%d, count=0, "
                "sha256=%s",
                self.args.projector_seed,
                refresh_global_step,
                hashlib.sha256(seed_payload).hexdigest(),
            )
            return
        logger.info(
            "DP-GRAPE projector seed state: root_projector_seed=%d, "
            "source=dedicated_cpu_generator, refresh_global_step=%d, "
            "count=%d, sha256=%s, first=%d, last=%d",
            self.args.projector_seed,
            refresh_global_step,
            len(projector_seeds),
            hashlib.sha256(seed_payload).hexdigest(),
            projector_seeds[0],
            projector_seeds[-1],
        )

    def _validate_and_write_dpgrape_manifest(self, model, optimizer):
        """Validate the implicit parameter/projector ordering and emit its manifest."""
        manifest = self.dpgrape_projected_manifest
        optimizer_entries = []
        for group_index, group in enumerate(optimizer.original_optimizer.param_groups):
            if "rank" not in group:
                continue
            for parameter in group["params"]:
                state = optimizer.original_optimizer.state[parameter]
                if "projector" not in state:
                    raise RuntimeError("DP-GRAPE projected parameter has no projector")
                optimizer_entries.append(
                    (parameter, state["projector"], group["rank"], group_index)
                )

        if len(optimizer_entries) != len(manifest):
            raise RuntimeError(
                f"Projector count mismatch: optimizer={len(optimizer_entries)}, manifest={len(manifest)}"
            )

        model_routes = {}
        projected_parameter_ids = {
            id(record["parameter"]) for record in manifest
        }
        module_index = 0
        for module_name, module in model.iterate_submodules_with_names(model._module):
            if not has_trainable_params(module):
                continue
            if (
                isinstance(module, (nn.Linear, nn.Embedding))
                and id(module.weight) in projected_parameter_ids
            ):
                model_routes.setdefault(id(module.weight), []).append(
                    (f"{module_name}.weight", model.projectors[module_index])
                )
            module_index += 1

        if set(model_routes) != projected_parameter_ids:
            raise RuntimeError(
                "Projected model-module coverage does not match the manifest"
            )

        for projector_index, (record, optimizer_entry) in enumerate(
            zip(manifest, optimizer_entries)
        ):
            parameter, projector, rank, group_index = optimizer_entry
            if parameter is not record["parameter"]:
                raise RuntimeError(
                    f"Parameter order mismatch at projector {projector_index}: "
                    f"manifest={record['parameter_name']}"
                )
            routes = model_routes[id(parameter)]
            route_names = {name for name, _ in routes}
            if record["parameter_name"] not in route_names:
                raise RuntimeError(
                    f"Canonical module route is missing for {record['parameter_name']}: "
                    f"routes={sorted(route_names)}"
                )
            if any(module_projector is not projector for _, module_projector in routes):
                raise RuntimeError(
                    f"Projector object mismatch for a use site of {record['parameter_name']}"
                )
            if record["parameter_name"] == "roberta.embeddings.word_embeddings.weight":
                expected_aliases = {
                    "roberta.embeddings.word_embeddings.weight",
                    "lm_head.decoder.weight",
                }
                if route_names != expected_aliases:
                    raise RuntimeError(
                        f"Tied embedding use-site mismatch: actual={sorted(route_names)}"
                    )
            if rank != record["assigned_rank"] or projector.rank != rank:
                raise RuntimeError(
                    f"Projector rank mismatch for {record['parameter_name']}: "
                    f"manifest={record['assigned_rank']}, group={rank}, projector={projector.rank}"
                )
            if group_index != record["group_index"]:
                raise RuntimeError(
                    f"Optimizer group mismatch for {record['parameter_name']}: "
                    f"manifest={record['group_index']}, actual={group_index}"
                )
            record["projector_index"] = projector_index

        logger.info(
            "DP-GRAPE manifest validated: layout=%s, tensors=%d, params=%d, "
            "optimizer_groups=%d, carrier_budget=%d",
            self.args.rank_layout,
            len(manifest),
            sum(record["numel"] for record in manifest),
            len(optimizer.original_optimizer.param_groups),
            self.dpgrape_carrier_budget,
        )
        for block_id in sorted({record["block_id"] for record in manifest}):
            block_records = [record for record in manifest if record["block_id"] == block_id]
            logger.info(
                "DP-GRAPE block manifest: block=%d, rank=%d, tensors=%d, params=%d",
                block_id,
                block_records[0]["assigned_rank"],
                len(block_records),
                sum(record["numel"] for record in block_records),
            )

        if self.args.projected_manifest_path:
            manifest_path = Path(self.args.projected_manifest_path)
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = [
                "index",
                "parameter_name",
                "block_id",
                "shape",
                "numel",
                "assigned_rank",
                "phase1_rank",
                "phase2_rank",
                "group_index",
                "projector_index",
                "carrier_coordinates",
                "implicit_projection",
                "phase1_carrier_coordinates",
                "phase2_carrier_coordinates",
                "cumulative_carrier_coordinates",
            ]
            with manifest_path.open("w", newline="") as manifest_file:
                writer = csv.DictWriter(manifest_file, fieldnames=fieldnames)
                writer.writeheader()
                for index, record in enumerate(manifest):
                    writer.writerow(
                        {
                            "index": index,
                            "parameter_name": record["parameter_name"],
                            "block_id": record["block_id"],
                            "shape": "x".join(str(dim) for dim in record["shape"]),
                            "numel": record["numel"],
                            "assigned_rank": record["assigned_rank"],
                            "phase1_rank": record["phase1_rank"],
                            "phase2_rank": record["phase2_rank"],
                            "group_index": record["group_index"],
                            "projector_index": record["projector_index"],
                            "carrier_coordinates": record["carrier_coordinates"],
                            "implicit_projection": record["implicit_projection"],
                            "phase1_carrier_coordinates": record["phase1_carrier_coordinates"],
                            "phase2_carrier_coordinates": record["phase2_carrier_coordinates"],
                            "cumulative_carrier_coordinates": record["cumulative_carrier_coordinates"],
                        }
                    )
            logger.info("DP-GRAPE projected manifest written to %s", manifest_path)

    def create_optimizer_and_scheduler(self, num_training_steps: int):
        """
        Based on Transformers' default one, we add fixing layer option where the bottom n layers' parameters
        are fixed and only the top layers are further fine-tuned.
        """
        if self.args.hf_inference_model:
            return
        
        # Following params have requires_grad = True but gradients are not computed for them
        # If requires_grad is not turned off for them there is a memory leakage issue with opacus at
        # every step that may eventually cause CUDA OOM
        target_params = ["roberta.pooler.dense.weight", "roberta.pooler.dense.bias", 
                         "classifier.weight", "classifier.bias"]
        for name, param in self.model.named_parameters():
            if name in target_params:
                param.requires_grad = False

        carrier_galore_entries = None
        self.private_carrier_records = []
        self._s3e3_tail_mode = is_tail_mechanism_mode(self.args.private_carrier_mode)
        if self.args.dpgrape:
            target_modules = ["attn", "attention", "dense", "mlp"]
            skip_modules = ["lm_head"]
            carrier_galore_entries = []
            for module_name, module in self.model.named_modules():
                if not isinstance(module, torch.nn.Linear) \
                    or not any(target_key in module_name for target_key in target_modules) \
                    or any(key in module_name for key in skip_modules):
                    continue
                if module.weight.requires_grad:
                    carrier_galore_entries.append(
                        (f"{module_name}.weight", module.weight)
                    )
            eligible_named_parameters = [
                (name, parameter)
                for name, parameter in self.model.named_parameters()
                if parameter.requires_grad
            ]
            self.private_carrier_records = build_parameter_records(
                eligible_named_parameters, carrier_galore_entries
            )
            if self._s3e3_tail_mode:
                apply_tail_mechanism_mode(
                    self.private_carrier_records, self.args.private_carrier_mode
                )
            else:
                apply_private_carrier_mode(
                    self.private_carrier_records, self.args.private_carrier_mode
                )
            # Rebuild the projected set after masking.  Closure modes add the
            # three large structural-tail tensors; legacy modes retain the
            # original 72 encoder matrices exactly.
            if self._s3e3_tail_mode:
                carrier_galore_entries = projected_entries_for_tail_mode(
                    self.private_carrier_records, self.args.private_carrier_mode
                )
            else:
                carrier_galore_entries = projected_entries_from_records(
                    self.private_carrier_records, self.args.private_carrier_mode
                )
            if self.args.private_carrier_strict_contract:
                if self._s3e3_tail_mode:
                    validate_tail_mechanism_contract(
                        self.private_carrier_records, self.args.private_carrier_mode,
                        rank=int(self.args.subspace_r),
                    )
                else:
                    validate_roberta_sst2_contract(
                        self.private_carrier_records, self.args.private_carrier_mode
                    )
            pre_optimizer_summary = (
                summarize_tail_mechanism_records(self.private_carrier_records)
                if self._s3e3_tail_mode
                else summarize_parameter_records(self.private_carrier_records)
            )
            logger.info(
                "Private carrier pre-optimizer: mode=%s, active_tensors=%d, "
                "active_coordinates=%d, frozen_tensors=%d, frozen_coordinates=%d",
                self.args.private_carrier_mode,
                pre_optimizer_summary["active"]["tensors"],
                pre_optimizer_summary["active"]["coordinates"],
                pre_optimizer_summary["frozen"]["tensors"],
                pre_optimizer_summary["frozen"]["coordinates"],
            )

        if self.optimizer is None:
            params = {}
            for n, p in self.model.named_parameters():
                if p.requires_grad:
                    if self.args.fix_layers > 0:
                        if 'encoder.layer' in n:
                            try:
                                layer_num = int(n[n.find('encoder.layer') + 14:].split('.')[0])
                            except:
                                print(n)
                                raise Exception("")
                            if layer_num >= self.args.fix_layers:
                                print('yes', n)
                                params[n] = p
                            else:
                                print('no ', n)
                        elif 'embeddings' in n:
                            print('no ', n)
                        else:
                            print('yes', n)
                            params[n] = p
                    else:
                        params[n] = p
            no_decay = ["bias", "LayerNorm.weight"]
            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in params.items() if not any(nd in n for nd in no_decay)],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [p for n, p in params.items() if any(nd in n for nd in no_decay)],
                    "weight_decay": 0.0,
                },
            ]
            if self.args.dpgrape:
                galore_entries = [
                    (name, parameter)
                    for name, parameter in carrier_galore_entries
                    if parameter.requires_grad
                ]
                block_pattern = re.compile(r"(?:^|\.)roberta\.encoder\.layer\.(\d+)\.")
                core_galore_entries = [
                    entry for entry in galore_entries if block_pattern.search(entry[0])
                ]
                tail_galore_entries = [
                    entry for entry in galore_entries if not block_pattern.search(entry[0])
                ]
                galore_params = [parameter for _, parameter in galore_entries]
                id_galore_params = [id(p) for p in galore_params]
                logger.info(f"Total params with GaLore enabled: {sum(p.numel() for p in galore_params) / 1_000_000:.2f}M")
                
                # Make parameters without "rank" to another group
                regular_params = [p for p in self.model.parameters() if id(p) not in id_galore_params and p.requires_grad]
                schedule_spec = self._rank_schedule_spec()
                if not galore_entries:
                    param_groups = [
                        {"params": regular_params, "weight_decay": self.args.weight_decay}
                    ]
                    rank_by_block = {}
                elif schedule_spec is None and self.args.rank_layout == "legacy":
                    param_groups = [
                        {"params": regular_params, "weight_decay": self.args.weight_decay},
                        {
                            "params": [parameter for _, parameter in core_galore_entries],
                            "rank": self.args.subspace_r,
                            "update_proj_gap": self.args.subspace_T,
                            "scale": 1.0,
                            "proj_type": "std",
                            "weight_decay": self.args.weight_decay,
                        },
                    ]
                    if tail_galore_entries:
                        param_groups.append(
                            {
                                "params": [parameter for _, parameter in tail_galore_entries],
                                "rank": self.args.subspace_r,
                                "update_proj_gap": self.args.subspace_T,
                                "scale": 1.0,
                                "proj_type": "std",
                                "weight_decay": self.args.weight_decay,
                                "implicit_projection": True,
                            }
                        )
                    rank_by_block = {block_id: self.args.subspace_r for block_id in range(12)}
                else:
                    layouts = {
                        "uniform16": (16, 16),
                        "lower8_upper24": (8, 24),
                        "lower24_upper8": (24, 8),
                    }
                    if schedule_spec is not None:
                        lower_rank = upper_rank = schedule_spec["phase1_rank"]
                    else:
                        if self.args.rank_layout not in layouts:
                            raise ValueError(
                                f"Unsupported rank_layout={self.args.rank_layout!r}; "
                                f"expected one of legacy, {', '.join(layouts)}"
                            )
                        lower_rank, upper_rank = layouts[self.args.rank_layout]
                    rank_by_block = {
                        block_id: lower_rank if block_id < 6 else upper_rank
                        for block_id in range(12)
                    }
                    entries_by_block = {block_id: [] for block_id in range(12)}
                    for parameter_name, parameter in core_galore_entries:
                        match = block_pattern.search(parameter_name)
                        if match is None:
                            raise RuntimeError(
                                f"Projected parameter is outside RoBERTa encoder blocks: {parameter_name}"
                            )
                        block_id = int(match.group(1))
                        if block_id not in entries_by_block:
                            raise RuntimeError(
                                f"Projected parameter has invalid block {block_id}: {parameter_name}"
                            )
                        entries_by_block[block_id].append((parameter_name, parameter))
                    if set(block_id for block_id, entries in entries_by_block.items() if entries) != set(range(12)):
                        raise RuntimeError("Projected block coverage is not exactly 0..11")
                    param_groups = [
                        {"params": regular_params, "weight_decay": self.args.weight_decay}
                    ]
                    for block_id in range(12):
                        param_groups.append(
                            {
                                "params": [parameter for _, parameter in entries_by_block[block_id]],
                                "rank": rank_by_block[block_id],
                                "update_proj_gap": self.args.subspace_T,
                                "scale": 1.0,
                                "proj_type": "std",
                                "weight_decay": self.args.weight_decay,
                            }
                        )
                    if tail_galore_entries:
                        param_groups.append(
                            {
                                "params": [parameter for _, parameter in tail_galore_entries],
                                "rank": schedule_spec["phase1_rank"] if schedule_spec is not None else self.args.subspace_r,
                                "update_proj_gap": self.args.subspace_T,
                                "scale": 1.0,
                                "proj_type": "std",
                                "weight_decay": self.args.weight_decay,
                                "implicit_projection": True,
                            }
                        )

                grouped_ids = [id(parameter) for group in param_groups for parameter in group["params"]]
                if self._s3e3_tail_mode:
                    missing_probe_parameters = [
                        record["parameter"]
                        for record in self.private_carrier_records
                        if bool(record["optimizer_member"])
                        and id(record["parameter"]) not in set(grouped_ids)
                    ]
                    if missing_probe_parameters:
                        param_groups.append({
                            "params": missing_probe_parameters,
                            "weight_decay": self.args.weight_decay,
                            "s3e3_auxiliary": True,
                        })
                    grouped_ids = [id(parameter) for group in param_groups for parameter in group["params"]]
                    trainable_ids = [
                        id(record["parameter"])
                        for record in self.private_carrier_records
                        if bool(record["optimizer_member"])
                    ]
                else:
                    trainable_ids = [id(parameter) for parameter in self.model.parameters() if parameter.requires_grad]
                if len(grouped_ids) != len(set(grouped_ids)):
                    raise RuntimeError("Optimizer parameter groups contain duplicate parameter objects")
                if set(grouped_ids) != set(trainable_ids):
                    raise RuntimeError("Optimizer parameter groups do not match the trainable parameter set")

                if self._s3e3_tail_mode:
                    self.private_carrier_summary = finalize_tail_mechanism_records(
                        self.private_carrier_records, param_groups,
                        self.args.private_carrier_mode, int(self.args.subspace_r),
                    )
                else:
                    self.private_carrier_summary = finalize_parameter_records(
                        self.private_carrier_records, param_groups,
                        self.args.private_carrier_mode,
                    )
                if self.args.private_carrier_strict_contract:
                    if self._s3e3_tail_mode:
                        validate_tail_mechanism_contract(
                            self.private_carrier_records, self.args.private_carrier_mode,
                            rank=int(self.args.subspace_r),
                        )
                    else:
                        validate_roberta_sst2_contract(
                            self.private_carrier_records, self.args.private_carrier_mode
                        )
                if self.args.private_carrier_manifest_path:
                    if self._s3e3_tail_mode:
                        write_tail_role_manifest(
                            self.private_carrier_records,
                            self.args.private_carrier_manifest_path,
                        )
                    else:
                        write_parameter_manifest(
                            self.private_carrier_records,
                            self.args.private_carrier_manifest_path,
                        )
                logger.info(
                    "Private carrier finalized: mode=%s, tensors=%d, coordinates=%d",
                    self.args.private_carrier_mode,
                    self.private_carrier_summary["private_carrier"]["tensors"],
                    self.private_carrier_summary["private_carrier"]["coordinates"],
                )
                self._capture_private_carrier_frozen_checksums()

                group_index_by_parameter = {
                    id(parameter): group_index
                    for group_index, group in enumerate(param_groups)
                    for parameter in group["params"]
                }
                projected_name_by_id = {
                    id(parameter): parameter_name for parameter_name, parameter in galore_entries
                }
                self.dpgrape_projected_manifest = []
                for group_index, group in enumerate(param_groups):
                    if "rank" not in group:
                        continue
                    for parameter in group["params"]:
                        parameter_name = projected_name_by_id[id(parameter)]
                        match = re.search(r"(?:^|\.)roberta\.encoder\.layer\.(\d+)\.", parameter_name)
                        block_id = int(match.group(1)) if match is not None else -1
                        assigned_rank = int(group["rank"])
                        phase2_rank = (
                            schedule_spec["phase2_rank"] if schedule_spec is not None else assigned_rank
                        )
                        shape = tuple(parameter.shape)
                        self.dpgrape_projected_manifest.append(
                            {
                                "parameter_name": parameter_name,
                                "parameter": parameter,
                                "block_id": block_id,
                                "shape": shape,
                                "numel": parameter.numel(),
                                "assigned_rank": assigned_rank,
                                "phase1_rank": assigned_rank,
                                "phase2_rank": phase2_rank,
                                "group_index": group_index_by_parameter[id(parameter)],
                                "projector_index": None,
                                "implicit_projection": bool(group.get("implicit_projection", False)),
                                "carrier_coordinates": assigned_rank * max(shape),
                                "phase1_carrier_coordinates": assigned_rank * max(shape),
                                "phase2_carrier_coordinates": phase2_rank * max(shape),
                                "cumulative_carrier_coordinates": (
                                    assigned_rank * max(shape) * self.args.switch_step
                                    + phase2_rank * max(shape)
                                    * (self.args.max_steps - self.args.switch_step)
                                ),
                            }
                        )
                self.dpgrape_carrier_budget = sum(
                    record["carrier_coordinates"] for record in self.dpgrape_projected_manifest
                )
                self.dpgrape_phase2_carrier_budget = sum(
                    record["phase2_carrier_coordinates"]
                    for record in self.dpgrape_projected_manifest
                )
                self.dpgrape_cumulative_carrier_budget = sum(
                    record["cumulative_carrier_coordinates"]
                    for record in self.dpgrape_projected_manifest
                )
                if schedule_spec is not None:
                    expected_projected = 75 if (
                        self.args.private_carrier_mode.startswith("closure_")
                        or self.args.private_carrier_mode == "tail_projected"
                    ) else 72
                    if len(self.dpgrape_projected_manifest) != expected_projected:
                        raise RuntimeError(
                            f"Projected tensor count mismatch: expected={expected_projected}, "
                            f"actual={len(self.dpgrape_projected_manifest)}"
                        )
                    expected_cumulative_budget = sum(
                        record["phase1_carrier_coordinates"] * self.args.switch_step
                        + record["phase2_carrier_coordinates"]
                        * (self.args.max_steps - self.args.switch_step)
                        for record in self.dpgrape_projected_manifest
                    )
                    if self.dpgrape_cumulative_carrier_budget != expected_cumulative_budget:
                        raise RuntimeError(
                            "Experiment 3 cumulative carrier budget mismatch: "
                            f"actual={self.dpgrape_cumulative_carrier_budget}, "
                            f"expected={expected_cumulative_budget}"
                        )
                    logger.info(
                        "DP-GRAPE two-stage budget: schedule=%s, phase1_rank=%d, "
                        "phase2_rank=%d, switch_step=%d, phase1_per_step=%d, "
                        "phase2_per_step=%d, cumulative=%d",
                        schedule_spec["schedule"],
                        schedule_spec["phase1_rank"],
                        schedule_spec["phase2_rank"],
                        self.args.switch_step,
                        self.dpgrape_carrier_budget,
                        self.dpgrape_phase2_carrier_budget,
                        self.dpgrape_cumulative_carrier_budget,
                    )
                self.optimizer = DPGrapeAdamW(param_groups, 
                            lr=self.args.learning_rate,
                            betas=(self.args.adam_beta1, self.args.adam_beta2),
                            eps=self.args.adam_epsilon)
                self.optimizer.expansion_state_strategy = (
                    self.args.expansion_state_strategy
                )
            elif self.args.optimizer == 'adam':
                self.optimizer = AdamW(
                    optimizer_grouped_parameters,
                    lr=self.args.learning_rate,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
            elif self.args.optimizer == 'sgd':
                self.optimizer = SGD(
                    optimizer_grouped_parameters,
                    lr=self.args.learning_rate
                )
            else:
                raise NotImplementedError
        if self.lr_scheduler is None:
            self.lr_scheduler = get_scheduler(
                self.args.lr_scheduler_type,
                optimizer=self.optimizer,
                num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                num_training_steps=num_training_steps,
            )

    def should_optim(self, name, param):
        return (not self.args.layer_wise_optim or f".{self.state.global_step % self.model.config.num_hidden_layers}." in name) and param.requires_grad


    def zo_forward(self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]]) -> torch.Tensor:
        model.eval()
        inputs = self._prepare_inputs(inputs)
        if self.args.optimize_acc:
            loss, logits = model(**inputs)
            preds = F.softmax(logits, dim=-1)
            acc = torch.sum(torch.argmax(preds, 1) == inputs['labels']) / len(preds)
            loss = -acc
        else:
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            if self.args.n_gpu > 1:
                loss = loss.mean()  # mean() to average on multi-gpu parallel training
        self.state.zo_forward_step += 1
        return loss.detach()


    def efficient_perturb_parameters(self, model: nn.Module, random_seed: int, scaling_factor=1):
        torch.manual_seed(random_seed)
        for name, param in self.named_parameters_to_optim:
            z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
            param.data = param.data + scaling_factor * z * self.args.zero_order_eps
        return model

    
    def perturb_parameters(self, model: nn.Module, random_vector=None, scaling_factor=1):
        if random_vector is None:
            random_vector = {}

        for name, param in self.named_parameters_to_optim:
            if name in random_vector:
                z = random_vector[name]
            else:
                z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
                random_vector[name] = z
            param.data = param.data + scaling_factor * z * self.args.zero_order_eps

        return model, random_vector


    def get_num_samples(self):
        if self.args.zero_order_sample_scheduler is None:
            noise_sample_time = 1 
        elif self.args.zero_order_sample_scheduler == "linear":
            noise_sample_time = max(1, int(self.state.global_step / self.args.max_steps * self.args.zero_order_sample))
        elif self.args.zero_order_sample_scheduler == "constant":
            noise_sample_time = int(self.args.zero_order_sample)
        else:
            raise NotImplementedError

        return noise_sample_time

    def train(self, model_path=None, dev_objective=None):
        """
        Main training entry point.

        The training logic is directly borrowed from transformers.Trainer (version 3.0.2).
        Add early stopping.
        """

        # Set up a file handler to write logs to a file
        file_handler = FileHandler(self.args.log_file)
        file_handler.setLevel(logging.INFO)  # Set the desired log level, e.g., INFO, DEBUG, etc.

        # Create a formatter and set it for the file handler
        formatter = Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)

        # Add the file handler to the logger
        logger.addHandler(file_handler)


        if self.args.from_linearhead and model_path is None:
            super().train(model_path, dev_objective) # Train output layer using LinearHeadTrainer

        self.best_dir = None
        self.objective = -float("inf")
        self.dev_objective = dev_objective if dev_objective is not None else default_dev_objective

        # Data loading.
        train_dataloader = self.get_train_dataloader()
        num_update_steps_per_epoch = len(train_dataloader) // self.args.gradient_accumulation_steps
        if num_update_steps_per_epoch == 0:
            num_update_steps_per_epoch = 1
        if self.args.max_steps > 0:
            t_total = self.args.max_steps
            num_train_epochs = self.args.max_steps // num_update_steps_per_epoch + int(
                self.args.max_steps % num_update_steps_per_epoch > 0
            )
        else:
            t_total = int(len(train_dataloader) // self.args.gradient_accumulation_steps * self.args.num_train_epochs)
            num_train_epochs = self.args.num_train_epochs

        self.create_optimizer_and_scheduler(num_training_steps=t_total)
        optimizer = self.optimizer
        scheduler = self.lr_scheduler

        # Check if saved optimizer or scheduler states exist
        if (
            model_path is not None
            and os.path.isfile(os.path.join(model_path, "optimizer.pt"))
            and os.path.isfile(os.path.join(model_path, "scheduler.pt"))
        ):
            # Load in optimizer and scheduler states
            optimizer.load_state_dict(
                torch.load(os.path.join(model_path, "optimizer.pt"), map_location=self.args.device)
            )
            scheduler.load_state_dict(torch.load(os.path.join(model_path, "scheduler.pt")))

        model = self.model

        if self.args.fp16 and _use_apex:
            if not transformers.is_apex_available():
                raise ImportError("Please install apex from https://www.github.com/nvidia/apex to use fp16 training.")
            model, optimizer = amp.initialize(model, optimizer, opt_level=self.args.fp16_opt_level)


        # Multi-gpu training (should be after apex fp16 initialization)
        if "LOCAL_RANK" in os.environ:
            if self.args.dpgrape or self.args.dpadam:
                model = DPDDP(model)
            else:
                model = torch.nn.parallel.DistributedDataParallel(
                    model,
                    device_ids=[self.args.local_rank],
                    output_device=self.args.local_rank,
                    find_unused_parameters=True,
                )

        """
        # Distributed training (should be after apex fp16 initialization)
        if self.args.local_rank != -1:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.args.local_rank],
                output_device=self.args.local_rank,
                find_unused_parameters=True,
            )"""

        # Train
        if transformers.is_torch_tpu_available():
            total_train_batch_size = self.args.train_batch_size * xm.xrt_world_size()
        else:
            total_train_batch_size = (
                self.args.train_batch_size
                * self.args.gradient_accumulation_steps
                * (torch.distributed.get_world_size() if "LOCAL_RANK" in os.environ else 1)
            )
        logger.info("***** Running training *****")
        logger.info("  Num examples = %d", self.num_examples(train_dataloader))
        logger.info("  Num Epochs = %d", num_train_epochs)
        logger.info("  Instantaneous batch size per device = %d", self.args.per_device_train_batch_size)
        logger.info("  Total train batch size (w. parallel, distributed & accumulation) = %d", total_train_batch_size)
        logger.info("  Gradient Accumulation steps = %d", self.args.gradient_accumulation_steps)
        logger.info("  Total optimization steps = %d", t_total)

        self.state = TrainerState()
        self.state.global_step = 0
        start_time = time.time()
        self.state.zo_forward_step = 0
        self.epoch = 0
        epochs_trained = 0
        steps_trained_in_current_epoch = 0

        if self.args.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        # Check if continuing training from a checkpoint
        if model_path is not None:
            # set global_step to global_step of last saved checkpoint from model path
            try:
                self.state.global_step = int(model_path.split("-")[-1].split("/")[0])
                epochs_trained = self.state.global_step // (len(train_dataloader) // self.args.gradient_accumulation_steps)
                steps_trained_in_current_epoch = self.state.global_step % (
                    len(train_dataloader) // self.args.gradient_accumulation_steps
                )

                logger.info("  Continuing training from checkpoint, will skip to saved global_step")
                logger.info("  Continuing training from epoch %d", epochs_trained)
                logger.info("  Continuing training from global step %d", self.state.global_step)
                logger.info("  Will skip the first %d steps in the first epoch", steps_trained_in_current_epoch)
            except ValueError:
                self.state.global_step = 0
                logger.info("  Starting fine-tuning.")

        tr_loss = torch.tensor(0.0).to(self.args.device)
        logging_loss_scalar = 0.0
        model.zero_grad()
        metrics = None

        # set up dp parameters:
        schedule_spec = self._rank_schedule_spec() if self.args.dpgrape else None
        if self.args.dpzero or self.args.dpgrape or self.args.dpadam:
            if "LOCAL_RANK" in os.environ:
                k = model.module.num_k
                num_labels = model.module.num_labels
            else:
                k = model.num_k
                num_labels = model.num_labels
            sample_rate= total_train_batch_size / (k *  num_labels)
            multiplier = get_noise_multiplier(target_epsilon=self.args.dp_epsilon,
                                              target_delta=self.args.dp_delta,
                                              steps=t_total,
                                              sample_rate=sample_rate,
                                              )
            if self._b3_enabled() and self.args.b3_noise_multiplier_override > 0:
                multiplier = float(self.args.b3_noise_multiplier_override)
            if self._b4_enabled() and self.args.b4_noise_multiplier_override > 0:
                multiplier = float(self.args.b4_noise_multiplier_override)
            if self._b41_enabled() and self.args.b41_noise_multiplier_override > 0:
                multiplier = float(self.args.b41_noise_multiplier_override)
            if self._b42_enabled() and self.args.b42_noise_multiplier_override > 0:
                multiplier = float(self.args.b42_noise_multiplier_override)
            if self._b5_enabled() and self.args.b5_noise_multiplier_override > 0:
                multiplier = float(self.args.b5_noise_multiplier_override)
            if self._s3e3_tail_mode and self.args.tail_mechanism_noise_multiplier_override > 0:
                multiplier = float(self.args.tail_mechanism_noise_multiplier_override)
            if getattr(self.args, "tail_mechanism_non_private", False):
                multiplier = 0.0
            print("NOISE MULTIPLIER: ", multiplier)
            logger.info(
                "DP privacy calibration: logical_sample_rate=%.10f, steps=%d, "
                "target_epsilon=%s, delta=%s, noise_multiplier=%.14f",
                sample_rate,
                t_total,
                self.args.dp_epsilon,
                self.args.dp_delta,
                multiplier,
            )
            self.dpzero_gaussian_std = 2 * multiplier * self.args.dp_clip_threshold / total_train_batch_size

        # DP-Grape - use opacus
        if self.args.dpgrape:
            privacy_engine = PrivacyEngineModified()
            model.train()  # Required for opacus
            noise_generator = torch.Generator(device=self.args.device).manual_seed(
                self.args.dp_noise_seed
            )
            projector_generator = torch.Generator(device="cpu").manual_seed(
                self.args.projector_seed
            )
            self._experiment_noise_generator = noise_generator
            self._experiment_projector_generator = projector_generator
            self._experiment_noise_initial_state_sha256 = hashlib.sha256(
                noise_generator.get_state().cpu().numpy().tobytes()
            ).hexdigest()

            if self.args.dp_clip_strategy == 'per_layer':
                # Layerwise clipping: Each layer has the same clipping threshold. The total grad norm is still bounded by `args.clip_C`.
                n_layers = len([(n, p) for n, p in model.named_parameters() if p.requires_grad])
                max_grad_norm_list = [self.args.dp_clip_threshold / np.sqrt(n_layers)] * n_layers
                model, optimizer, train_dataloader = privacy_engine.make_private(
                    module=model,
                    optimizer=optimizer,
                    data_loader=train_dataloader,
                    noise_multiplier=multiplier,
                    max_grad_norm=max_grad_norm_list,
                    clipping="per_layer",
                    poisson_sampling=False,
                    random_proj=True,
                    grad_sample_mode="projected",
                    noise_generator=noise_generator,
                    accountant_sample_rate=sample_rate,
                )
            elif self.args.dp_clip_strategy == 'flat':
                model, optimizer, train_dataloader = privacy_engine.make_private(
                        module=model,
                        optimizer=optimizer,
                        data_loader=train_dataloader,
                        noise_multiplier=multiplier,
                        max_grad_norm=self.args.dp_clip_threshold,
                        clipping="flat",
                        poisson_sampling=False,
                        random_proj=True,
                        grad_sample_mode="projected",
                        noise_generator=noise_generator,
                        accountant_sample_rate=sample_rate,
                        disable_accountant=bool(
                            getattr(self.args, "tail_mechanism_non_private", False)
                        ),
                    )
            if self._s3e3_tail_mode:
                optimizer.s3e3_paired_noise_base_seed = int(self.args.dp_noise_seed)
                optimizer.s3e3_non_private = bool(
                    getattr(self.args, "tail_mechanism_non_private", False)
                )
                optimizer.s3e3_public_probe_path = getattr(
                    self.args, "tail_mechanism_public_probe_path", None
                )
                optimizer.s3e3_public_update_path = getattr(
                    self.args, "tail_mechanism_public_update_path", None
                )
                logger.warning(
                    "Experiment-3 mechanism configured: mode=%s paired_noise_seed=%d "
                    "non_private=%s",
                    self.args.private_carrier_mode,
                    self.args.dp_noise_seed,
                    optimizer.s3e3_non_private,
                )
            logger.info(
                "DP privacy tracking hook: physical_sample_rate=%.10f, "
                "logical_accountant_sample_rate=%.10f, projector_seed=%d, "
                "dp_noise_seed=%d",
                1 / len(train_dataloader), sample_rate,
                self.args.projector_seed, self.args.dp_noise_seed,
            )
            nested_schedule = bool(
                (schedule_spec and schedule_spec["nested"]) or self._b3_enabled() or self._b4_enabled() or self._b41_enabled() or self._b42_enabled() or self._b5_enabled()
            )
            optimizer.update_projectors(
                'gaussian',
                seed_generator=projector_generator,
                nested=nested_schedule,
                max_rank=(
                    self.args.b3_engineering_cap
                    if self._b3_enabled()
                    else 64 if self._b4_enabled() or self._b41_enabled() or self._b42_enabled() or self._b5_enabled()
                    else 24 if nested_schedule else None
                ),
                refresh=True,
                projection_scale_mode=self.args.projection_scale_mode,
                projection_reference_rank=self.args.projection_reference_rank,
            )
            logger.info(
                "DP-GRAPE projection scaling: mode=%s, reference_rank=%d, "
                "max_rank=%s, active_rank=%s",
                self.args.projection_scale_mode,
                self.args.projection_reference_rank,
                self.args.b3_engineering_cap
                if self._b3_enabled()
                else 64 if self._b4_enabled() or self._b41_enabled() or self._b42_enabled() or self._b5_enabled()
                else 24 if nested_schedule else schedule_spec["phase1_rank"] if schedule_spec else self.args.subspace_r,
                schedule_spec["phase1_rank"] if schedule_spec else self.args.subspace_r,
            )
            self._log_dpgrape_projector_seed_state(optimizer, refresh_global_step=0)
            model.update_projectors(optimizer)
            self._validate_and_write_dpgrape_manifest(model, optimizer)
            model.remove_hooks(keep_ddp_hooks=True)
            model.add_hooks()
            if self._rank_schedule_spec() is not None:
                logger.info("DP-GRAPE projector refresh at global_step=0")
            if nested_schedule and not self._b3_enabled() and not self._b4_enabled() and not self._b41_enabled() and not self._b42_enabled() and not self._b5_enabled():
                nested_validation = self._validate_nested_projectors(optimizer)
                logger.info(
                    "DP-GRAPE nested prefix validation: count=%d, sha256=%s",
                    nested_validation["projected_parameters"],
                    nested_validation["canonical_prefix_sha256"],
                )
            if self._b3_enabled():
                self._b3_controller = DynamicCarrierController(
                    B3Config(
                        mode=self.args.b3_mode,
                        engineering_cap=int(self.args.b3_engineering_cap),
                        result_dir=Path(self.args.b3_result_dir).resolve(),
                        max_steps=int(self.args.max_steps),
                        noise_multiplier=float(multiplier),
                        clip_threshold=float(self.args.dp_clip_threshold),
                        logical_batch_size=int(total_train_batch_size),
                        stage_length=int(self.args.b3_stage_length),
                        min_rank=int(self.args.b3_min_rank),
                        granularity=int(self.args.b3_rank_granularity),
                        reference_rank=int(self.args.projection_reference_rank),
                        selector_lambda=float(self.args.b3_selector_lambda),
                        refresh_step=int(self.args.b3_refresh_step),
                    ),
                    model,
                    optimizer,
                    self.dpgrape_projected_manifest,
                )
                logger.warning(
                    "B3 controller initialized: mode=%s cap=%d result_dir=%s",
                    self.args.b3_mode,
                    self.args.b3_engineering_cap,
                    self.args.b3_result_dir,
                )
            if self._b4_enabled():
                self._b4_controller = PrivateAdamBasisController(
                    B4Config(
                        mode=self.args.b4_mode,
                        result_dir=Path(self.args.b4_result_dir).resolve(),
                        max_steps=int(self.args.max_steps),
                        noise_multiplier=float(multiplier),
                        clip_threshold=float(self.args.dp_clip_threshold),
                        logical_batch_size=int(total_train_batch_size),
                        projector_seed=int(self.args.projector_seed),
                        stage_length=int(self.args.b4_stage_length),
                        probe_rank=int(self.args.b4_probe_rank),
                        probe_blocks=int(self.args.b4_probe_blocks),
                        probe_block_steps=int(self.args.b4_probe_block_steps),
                        snapshot_interval=int(self.args.b4_snapshot_interval),
                        factor_cap=int(self.args.b4_factor_cap),
                        residual_rank=int(self.args.b4_residual_rank),
                    ),
                    model,
                    optimizer,
                    self.dpgrape_projected_manifest,
                )
                logger.warning(
                    "B4 controller initialized: mode=%s result_dir=%s",
                    self.args.b4_mode,
                    self.args.b4_result_dir,
                )
            if self._b41_enabled():
                optimizer.b41_paired_noise_enabled = True
                optimizer.b41_paired_noise_base_seed = int(self.args.dp_noise_seed)
                resume = None
                if "branch" in self.args.b41_mode:
                    resume = self._load_b41_checkpoint(
                        self.args.b41_resume_checkpoint, model, optimizer, scheduler,
                        privacy_engine, noise_generator, projector_generator,
                    )
                    self.state.global_step = int(resume["global_step"])
                    epochs_trained = int(resume["epoch"])
                    self._b41_resume_payload = resume
                self._b41_controller = ExactHistoryController(
                    B41Config(
                        mode=self.args.b41_mode,
                        result_dir=Path(self.args.b41_result_dir).resolve(),
                        max_steps=int(self.args.max_steps),
                        noise_multiplier=float(multiplier),
                        clip_threshold=float(self.args.dp_clip_threshold),
                        logical_batch_size=int(total_train_batch_size),
                        projector_seed=int(self.args.projector_seed),
                        branch_id=str(self.args.b41_branch_id),
                        threshold=float(self.args.b41_threshold),
                        residual_rank=int(self.args.b41_residual_rank),
                        common_direction_path=(Path(self.args.b41_common_direction_path).resolve()
                                               if self.args.b41_common_direction_path else None),
                        stage_length=int(self.args.b41_stage_length),
                        probe_rank=int(self.args.b41_probe_rank),
                        probe_blocks=int(self.args.b41_probe_blocks),
                        probe_block_steps=int(self.args.b41_probe_block_steps),
                        snapshot_interval=int(self.args.b41_snapshot_interval),
                    ), model, optimizer, self.dpgrape_projected_manifest,
                )
                if "branch" in self.args.b41_mode:
                    # Backward hooks capture projector objects by value when
                    # registered. Checkpoint loading replaces those objects, so
                    # merely updating model.projectors is insufficient: rebuild
                    # hooks once, after the branch carrier is configured.
                    model.update_projectors(optimizer)
                    model.remove_hooks(keep_ddp_hooks=True)
                    model.add_hooks()
                logger.warning("B4.1 controller initialized: mode=%s branch=%s result_dir=%s",
                               self.args.b41_mode, self.args.b41_branch_id,
                               self.args.b41_result_dir)
            if self._b42_enabled():
                # Keyed noise gives all branches the same coordinate-indexed DP
                # noise stream without adding a mechanism or a private query.
                optimizer.b41_paired_noise_enabled = True
                optimizer.b41_paired_noise_base_seed = int(self.args.dp_noise_seed)
                resume = None
                if "branch" in self.args.b42_mode:
                    resume = self._load_b42_checkpoint(
                        self.args.b42_resume_checkpoint, model, optimizer, scheduler,
                        privacy_engine, noise_generator, projector_generator,
                    )
                    self.state.global_step = int(resume["global_step"])
                    epochs_trained = int(resume["epoch"])
                    self._b42_resume_payload = resume
                self._b42_controller = PreadamDenoiseController(
                    B42Config(
                        mode=self.args.b42_mode,
                        result_dir=Path(self.args.b42_result_dir).resolve(),
                        max_steps=int(self.args.max_steps),
                        noise_multiplier=float(multiplier),
                        clip_threshold=float(self.args.dp_clip_threshold),
                        logical_batch_size=int(total_train_batch_size),
                        projector_seed=int(self.args.projector_seed),
                        branch_id=str(self.args.b42_branch_id),
                        method=str(self.args.b42_method),
                        alpha=float(self.args.b42_alpha),
                        common_selection_path=str(self.args.b42_common_selection_path or ""),
                        stage_length=int(self.args.b42_stage_length),
                        probe_rank=int(self.args.b42_probe_rank),
                        probe_blocks=int(self.args.b42_probe_blocks),
                        probe_block_steps=int(self.args.b42_probe_block_steps),
                        snapshot_interval=int(self.args.b42_snapshot_interval),
                    ), model, optimizer, self.dpgrape_projected_manifest,
                )
                if "branch" in self.args.b42_mode:
                    model.update_projectors(optimizer)
                    model.remove_hooks(keep_ddp_hooks=True)
                    model.add_hooks()
                logger.warning("B4.2 controller initialized: mode=%s branch=%s method=%s alpha=%.2f result_dir=%s",
                               self.args.b42_mode, self.args.b42_branch_id,
                               self.args.b42_method, self.args.b42_alpha,
                               self.args.b42_result_dir)
            if self._b5_enabled():
                # Keyed per-coordinate noise, same derivation B4.1/B4.2 used: it adds no
                # mechanism and no private query, and keeps the noise stream comparable
                # across runs that share coordinates.
                optimizer.b41_paired_noise_enabled = True
                optimizer.b41_paired_noise_base_seed = int(self.args.dp_noise_seed)
                b5_config = B5Config(
                    mode=str(self.args.b5_mode),
                    result_dir=Path(self.args.b5_result_dir).resolve(),
                    run_id=str(self.args.b5_run_id),
                    max_steps=int(self.args.max_steps),
                    noise_multiplier=float(multiplier),
                    clip_threshold=float(self.args.dp_clip_threshold),
                    accumulation=int(self.args.gradient_accumulation_steps),
                    rank=int(self.args.b5_rank),
                    direction_source=str(self.args.b5_direction_source),
                    refresh_every=int(self.args.b5_refresh_every),
                    oracle_diagnostic=bool(self.args.b5_oracle_diagnostic),
                    snapshot_every=int(self.args.b5_snapshot_every),
                    clean_diagnostic=bool(self.args.b5_clean_diagnostic),
                    windows=parse_b5_windows(self.args.b5_windows),
                    projector_seed=int(self.args.projector_seed),
                    oracle_seed=int(self.args.b5_oracle_seed),
                    h0_replicates=int(self.args.b5_h0_replicates),
                    random_overlap_draws=int(self.args.b5_random_overlap_draws),
                    full_parameter_signature=bool(self.args.parameter_checksum_diagnostics),
                )
                if int(total_train_batch_size) != b5_config.logical_batch:
                    raise RuntimeError(
                        f"B5 logical batch mismatch: trainer={total_train_batch_size}, "
                        f"config={b5_config.logical_batch}"
                    )
                self._b5_controller = build_b5_controller(
                    b5_config, model, optimizer, self.dpgrape_projected_manifest,
                )
                logger.warning(
                    "B5 controller initialized: mode=%s run=%s source=%s refresh_every=%d "
                    "rank=%d logical_batch=%d sigma=%.14f nu=%.17g privacy=%s result_dir=%s",
                    b5_config.mode, b5_config.run_id, b5_config.direction_source,
                    b5_config.refresh_every, b5_config.rank, b5_config.logical_batch,
                    b5_config.noise_multiplier, b5_config.nu, b5_config.privacy_label,
                    self.args.b5_result_dir,
                )

        elif self.args.dpadam:
            privacy_engine = PrivacyEngine()
            model.train()  # Required for opacus

            if self.args.dp_clip_strategy == 'per_layer':
                # Layerwise clipping: Each layer has the same clipping threshold. The total grad norm is still bounded by `args.clip_C`.
                n_layers = len([(n, p) for n, p in model.named_parameters() if p.requires_grad])
                max_grad_norm_list = [self.args.dp_clip_threshold / np.sqrt(n_layers)] * n_layers
                model, optimizer, train_dataloader = privacy_engine.make_private(
                        module=model,
                        optimizer=optimizer,
                        data_loader=train_dataloader,
                        noise_multiplier=multiplier,
                        max_grad_norm=max_grad_norm_list,
                        clipping="per_layer",
                        poisson_sampling=False,
                        grad_sample_mode="hooks",
                    )
            elif self.args.dp_clip_strategy == 'flat':
                model, optimizer, train_dataloader = privacy_engine.make_private(
                        module=model,
                        optimizer=optimizer,
                        data_loader=train_dataloader,
                        noise_multiplier=multiplier,
                        max_grad_norm=self.args.dp_clip_threshold,
                        clipping="flat",
                        poisson_sampling=False,
                        grad_sample_mode="hooks",
                    )
        print("Optimizer:", type(optimizer), "\n")
        self._s4_audit = None
        if getattr(self.args, "tail_scale_result_dir", None) not in (None, "", "disabled"):
            from experiments.stage3_tail_scale.audit import TailScaleAudit
            self._s4_audit = TailScaleAudit(
                self.private_carrier_records, self.args.tail_update_multiplier,
                self.args.tail_scale_result_dir, self.args.tail_scale_public_probe,
                self.args.private_carrier_mode,
            )
            optimizer.original_optimizer.s4_audit = self._s4_audit
            optimizer.s4_enabled = True
            logger.warning("Experiment-4 tail scale configured: gamma=%s public=%s sampler=%s",
                           self.args.tail_update_multiplier, self.args.tail_scale_public_probe,
                           type(train_dataloader.sampler).__name__)
            logger.warning("Experiment-4 sampler provenance: requested=%s prepared=%s batch_sampler=%s",
                           getattr(self, "_s4_requested_sampler", "SequentialSampler"),
                           type(train_dataloader.sampler).__name__,
                           type(train_dataloader.batch_sampler).__name__)
        # The DP wrapper and canonical parameter metadata must already exist.
        from experiments.stage3_tail_rms.control import attach_controller
        self._s5_control = attach_controller(self.args, self.private_carrier_records, optimizer)
        if self._s5_control is not None:
            logger.warning("Experiment-5 RMS controller configured: alpha=%s reference=%s",
                           self.args.tail_rms_scale, self._s5_control.reference_sha)
        from experiments.stage3_core_guard import integration as s6
        s6.attach(self.args, optimizer)
        if getattr(self.args, "s6_probe_only", False):
            if not s6.enabled(self.args):
                raise RuntimeError("Probe requires experiment-6 configuration")
            s6.probe(self, model, optimizer)
            return TrainOutput(0, 0., {}), self.objective
        schedule_spec = self._rank_schedule_spec() if self.args.dpgrape else None
        experiment_eval_steps = self._experiment_eval_step_set()
        experiment_checkpoint_steps = self._experiment_checkpoint_step_set()
        logical_step_loss = torch.tensor(0.0).to(self.args.device)
        b3_pending_loss = None
        b4_pending_loss = None
        b4_stop_requested = False
        b41_pending_loss = None
        b41_stop_requested = False
        b42_pending_loss = None
        b42_stop_requested = False
        b5_pending_loss = None
        b5_stop_requested = False
        b5_step_iterator = None
        if schedule_spec is not None:
            self._rank_transition_count = 0
            self._phase1_start_time = time.time()
            self._experiment_data_order_hasher = hashlib.sha256()
            self._experiment_physical_batch_count = 0
            self._experiment_first_batch_identity_sha256 = None
            torch.cuda.reset_peak_memory_stats()
        if experiment_eval_steps is not None and 0 in experiment_eval_steps:
            step0_parameter_signature = self._trainable_parameter_signature(model)
            python_rng_before = random.getstate()
            numpy_rng_before = np.random.get_state()
            torch_cpu_rng_before = torch.get_rng_state().clone()
            torch_cuda_rng_before = [state.clone() for state in torch.cuda.get_rng_state_all()]
            step0_output = self.evaluate()
            numpy_rng_after = np.random.get_state()
            rng_restored = bool(
                random.getstate() == python_rng_before
                and numpy_rng_after[0] == numpy_rng_before[0]
                and np.array_equal(numpy_rng_after[1], numpy_rng_before[1])
                and numpy_rng_after[2:] == numpy_rng_before[2:]
                and torch.equal(torch.get_rng_state(), torch_cpu_rng_before)
                and len(torch.cuda.get_rng_state_all()) == len(torch_cuda_rng_before)
                and all(
                    torch.equal(after, before)
                    for after, before in zip(
                        torch.cuda.get_rng_state_all(), torch_cuda_rng_before
                    )
                )
            )
            if not rng_restored:
                raise RuntimeError("Step-0 evaluation changed an RNG state")
            step0_metrics = {
                key: float(value)
                for key, value in step0_output.metrics.items()
                if isinstance(value, (int, float, np.number))
            }
            self._append_transition_log(
                {
                    "record_type": "step0_evaluation",
                    "global_step": 0,
                    "eval": step0_metrics,
                    "rng_restored": True,
                    "before_optimizer_update": True,
                    "accountant_events": 0,
                    "parameter_signature": step0_parameter_signature,
                }
            )
            logger.info(
                "%s",
                {"global_step": 0, "eval": step0_output, "rng_restored": True},
            )
            model.train()
        last_global_step = 0 if schedule_spec is not None else -1
        for epoch in range(epochs_trained, int(num_train_epochs)):
            if isinstance(train_dataloader, DataLoader) and isinstance(train_dataloader.sampler, DistributedSampler):
                train_dataloader.sampler.set_epoch(epoch)

            resume_payload = getattr(self, "_b42_resume_payload", None)
            if resume_payload is None:
                resume_payload = getattr(self, "_b41_resume_payload", None)
            resuming_this_epoch = resume_payload is not None and epoch == int(resume_payload["epoch"])
            if resuming_this_epoch:
                torch.set_rng_state(resume_payload["epoch_start_cpu_rng_state"])
            epoch_start_cpu_rng_state = torch.get_rng_state().clone()
            if transformers.is_torch_tpu_available():
                parallel_loader = pl.ParallelLoader(train_dataloader, [self.args.device]).per_device_loader(
                    self.args.device
                )
                epoch_iterator = tqdm(parallel_loader, desc="Iteration", disable=not self.is_local_process_zero())
            else:
                epoch_iterator = tqdm(train_dataloader, desc="Iteration", disable=True)

            # Reset the past mems state at the beginning of each epoch if necessary.
            if self.args.past_index >= 0:
                self._past = None

            if resuming_this_epoch:
                physical_skip = int(resume_payload["physical_batches_completed_in_epoch"])
                resumed_iterator = iter(epoch_iterator)
                for _ in range(physical_skip):
                    next(resumed_iterator)
                random.setstate(resume_payload["python_rng_state"])
                np.random.set_state(resume_payload["numpy_rng_state"])
                torch.set_rng_state(resume_payload["torch_cpu_rng_state"])
                torch.cuda.set_rng_state_all(resume_payload["torch_cuda_rng_state_all"])
                noise_generator.set_state(resume_payload["dp_noise_generator_state"])
                projector_generator.set_state(resume_payload["projector_generator_state"])
                step_iterator = enumerate(resumed_iterator, start=physical_skip)
                if hasattr(self, "_b42_resume_payload"):
                    self._b42_resume_payload = None
                    logger.warning("B4.2 data iterator resumed after %d physical batches in epoch %d",
                                   physical_skip, epoch)
                else:
                    self._b41_resume_payload = None
                    logger.warning("B4.1 data iterator resumed after %d physical batches in epoch %d",
                                   physical_skip, epoch)
            else:
                step_iterator = enumerate(epoch_iterator)

            if self._b5_enabled():
                # Bounded look-ahead so the oracle pass can read "the next logical batch"
                # without changing the order training consumes batches in.
                step_iterator = BufferedBatchIterator(step_iterator)
                b5_step_iterator = step_iterator

            for step, inputs in step_iterator:

                if self.args.max_steps > 0 and self.state.global_step >= self.args.max_steps:
                    epoch_iterator.close()
                    break

                optimizer_step_performed = False

                if schedule_spec is not None:
                    batch_hasher = hashlib.sha256()
                    for input_name in sorted(inputs):
                        input_value = inputs[input_name]
                        if not torch.is_tensor(input_value):
                            continue
                        value = input_value.detach().cpu().contiguous()
                        batch_hasher.update(input_name.encode("utf-8") + b"\0")
                        batch_hasher.update(str(tuple(value.shape)).encode("ascii") + b"\0")
                        batch_hasher.update(str(value.dtype).encode("ascii") + b"\0")
                        batch_hasher.update(value.numpy().tobytes())
                    batch_digest = batch_hasher.hexdigest()
                    if self._experiment_first_batch_identity_sha256 is None:
                        self._experiment_first_batch_identity_sha256 = batch_digest
                    self._experiment_data_order_hasher.update(
                        bytes.fromhex(batch_digest)
                    )
                    self._experiment_physical_batch_count += 1

                if step % self.args.gradient_accumulation_steps == 0:
                    logical_step_start_time = time.time()
                    if self._b5_enabled():
                        # Refresh at the START of a logical step.  Doing it at the end of
                        # the previous one would hit an exhausted epoch iterator whenever a
                        # boundary lands on an epoch boundary (step 80 with accumulation 16
                        # is exactly 5 epochs; the 8-step cadence hits step 16, 32, ...).
                        self._b5_controller.maybe_refresh(
                            global_step=int(self.state.global_step),
                            first_inputs=inputs,
                            context=self._b5_context(
                                model, optimizer, step_iterator, train_dataloader
                            ),
                        )
                if self._b5_enabled():
                    self._b5_controller.note_batch(inputs)

                torch.cuda.empty_cache()

                if (
                    schedule_spec is not None
                    and not schedule_spec["fixed_schedule"]
                    and self.state.global_step == self.args.switch_step
                    and self.state.global_step != last_global_step
                ):
                    if schedule_spec["nested"]:
                        self._perform_nested_rank_transition(
                            model, optimizer, scheduler, privacy_engine
                        )
                    else:
                        self._perform_rank_transition(
                            model, optimizer, scheduler, privacy_engine
                        )
                elif self.args.dpgrape and not self._b3_enabled() and not self._b4_enabled() and not self._b41_enabled() and not self._b42_enabled() and not self._b5_enabled() and self.state.global_step % self.args.subspace_T == 0 and self.state.global_step != last_global_step:
                    if schedule_spec is not None and self.state.global_step != 0:
                        raise RuntimeError(
                            f"Unexpected scheduled projector refresh at global_step={self.state.global_step}"
                        )
                    optimizer.update_projectors('gaussian')
                    self._log_dpgrape_projector_seed_state(
                        optimizer, refresh_global_step=self.state.global_step
                    )
                    optimizer.zero_grad()
                    logger.info("DP-GRAPE projector refresh at global_step=%d", self.state.global_step)

                if self.args.sync_embedding_layers:
                    assert model.module.model_type == 'opt', 'did not implement embedding layer synchronization for non-OPT models'
                    model.module.model.decoder.embed_tokens.weight = model.module.lm_head.weight
                
                # Skip past any already trained steps if resuming training
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    continue
                    
                if self.args.zero_order_optim:
                    # Get parameters that should be optimized (for layer-wise optimization and prefix-tuning)
                    self.named_parameters_to_optim = []
                    for name, param in model.named_parameters():
                        if self.should_optim(name, param):
                            self.named_parameters_to_optim.append((name, param))

                    # get number of zs to sample
                    num_zs = self.get_num_samples()
                    if num_zs > 1:
                        assert self.args.zero_order_use_trainer_optim, 'cannot sample multiple zs without storing intermediate gradient. use trainer.'

                    for _ in range(num_zs):
                        # prepare for sampling new zs
                        random_vector = None
                        if self.args.efficient_zero_order:
                            random_seed = np.random.randint(1000000000)

                        with torch.no_grad():
                            # first function evaluation
                            if self.args.efficient_zero_order:
                                model = self.efficient_perturb_parameters(model, random_seed)
                            else:
                                model, random_vector = self.perturb_parameters(model)
                            loss1 = self.zo_forward(model, inputs)

                            # second function evaluation
                            if self.args.efficient_zero_order:
                                model = self.efficient_perturb_parameters(model, random_seed, scaling_factor=-2)
                            else:
                                model, random_vector = self.perturb_parameters(model, random_vector, scaling_factor=-2)
                            loss2 = self.zo_forward(model, inputs)

                        projected_grad = (loss1 - loss2) / (2 * self.args.zero_order_eps)

                        # DPZero gradient clipping and noise injection
                        if self.args.dpzero:
                            projected_grad = dpzero_clip(projected_grad, self.args.dpzero_clip_threshold).mean()
                            projected_grad += torch.randn(1).item() * self.dpzero_gaussian_std

                        # scale grad according to accumulation
                        if self.args.gradient_accumulation_steps > 1:
                            assert self.args.zero_order_use_trainer_optim, 'grad accumulation not implemented for non-trainer ZO yet'
                            projected_grad = projected_grad / self.args.gradient_accumulation_steps

                        # scale grad according to number of zs sampled
                        if not self.args.scale_lr_with_samples:
                            projected_grad = projected_grad / float(num_zs)

                        # store gradient in parameter buffer if using trainer
                        # o/w, the loop will exit after one round and the update will be applied directly (see below)
                        if self.args.zero_order_use_trainer_optim:
                            if self.args.efficient_zero_order:
                                torch.manual_seed(random_seed)

                            for name, param in self.named_parameters_to_optim:
                                # recover noise used in perturbations
                                if self.args.efficient_zero_order:
                                    z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
                                else:
                                    z = random_vector[name]

                                if param.grad is None:
                                    param.grad = projected_grad * z
                                else:
                                    param.grad += projected_grad * z

                        # reset model back to its parameters at start of step
                        if self.args.efficient_zero_order:
                            model = self.efficient_perturb_parameters(model, random_seed)
                        else:
                            model, random_vector = self.perturb_parameters(model, random_vector)

                    # apply gradient updates
                    # if using trainer, follow trainer logic to clip grad and check if parameters should be updated
                    if self.args.zero_order_use_trainer_optim:
                        if (step + 1) % self.args.gradient_accumulation_steps == 0 or (
                            # last step in epoch but step is always smaller than gradient_accumulation_steps
                            len(epoch_iterator) <= self.args.gradient_accumulation_steps
                            and (step + 1) == len(epoch_iterator)
                        ):
                            # Gradient norm clipping
                            if self.args.zero_order_clip_grad:
                                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.max_grad_norm)

                            # Update the parameters and step scheduler
                            optimizer.step()
                            scheduler.step()
                        
                            # logging
                            if (self.args.logging_steps > 0 and self.state.global_step % self.args.logging_steps == 0) or (
                                self.state.global_step == 1 and self.args.logging_first_step
                            ):
                                logs = {}
                                logs["loss"] = loss1.item()
                                if not self.args.zero_order_clip_grad:
                                    norm = 0.0
                                    for _, p in model.named_parameters():
                                        if p.grad is not None:
                                            norm += torch.sum(p.grad ** 2)
                                    norm = torch.sqrt(norm)
                                logs["grad_norm"] = norm.item()
                                logs["learning_rate"] = (
                                    scheduler.get_last_lr()[0]
                                    if version.parse(torch.__version__) >= version.parse("1.4")
                                    else scheduler.get_lr()[0]
                                )
                                logs["num_zs"] = num_zs
                                logs["global_step"] = self.state.global_step
                                logs["zo_forward_step"] = self.state.zo_forward_step
                                logs["max_steps"] = self.args.max_steps
                                logs["max_zo_forward_steps"] = self.args.max_zo_forward_steps
                                logs["time"] = time.time() - start_time
                                self.log(logs)
                                logger.info(str(logs))
                            
                            model.zero_grad()
                            self.state.global_step += 1
                            optimizer_step_performed = True
                            self.epoch = epoch + (step + 1) / len(epoch_iterator)
                    # if not using the trainer, the updates are resampled and directly applied to the parameters
                    else:
                        # Efficient mode 
                        # WARNING: no gradient accumulation when not storing the grad
                        assert self.args.gradient_accumulation_steps == 1, 'gradient accumulation is not supported for zero-order optimization'
                        assert self.args.zero_order_sample_scheduler is None
                        assert not self.args.zero_order_clip_grad, 'gradient clipping not implemented yet for non-trainer ZO'

                        if self.args.efficient_zero_order:
                            torch.manual_seed(random_seed)     
                        for name, param in self.named_parameters_to_optim:
                            if self.args.efficient_zero_order:
                                z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
                            else:
                                z = random_vector[name]
                            param.data = param.data - self.args.learning_rate * projected_grad * z 

                        if (self.args.logging_steps > 0 and self.state.global_step % self.args.logging_steps == 0) or (
                                self.state.global_step == 1 and self.args.logging_first_step
                            ):
                                logs = {}
                                if self.args.dpzero:
                                    logs["loss"] = loss1.mean().item()
                                else:
                                    logs["loss"] = loss1.item()
                                logs["learning_rate"] = self.args.learning_rate
                                logs["global_step"] = self.state.global_step
                                logs["zo_forward_step"] = self.state.zo_forward_step
                                logs["max_steps"] = self.args.max_steps
                                logs["max_zo_forward_steps"] = self.args.max_zo_forward_steps
                                logs["time"] = time.time() - start_time
                                logs["max_memory_allocated"] = torch.cuda.max_memory_allocated()
                                logs["max_memory_reserved"] = torch.cuda.max_memory_reserved()
                                self.log(logs)
                                logger.info(str(logs))


                        self.state.global_step += 1
                        optimizer_step_performed = True
                        self.epoch = epoch + (step + 1) / len(epoch_iterator)
                    

                # standard, non-ZO optimization
                else:
                    current_loss = self.training_step(model, inputs)
                    tr_loss += current_loss
                    logical_step_loss += current_loss
                    last_global_step = self.state.global_step

                    if (step + 1) % self.args.gradient_accumulation_steps == 0 or (
                        # last step in epoch but step is always smaller than gradient_accumulation_steps
                        len(epoch_iterator) <= self.args.gradient_accumulation_steps
                        and (step + 1) == len(epoch_iterator)
                    ):
                        if not self.args.dpgrape and not self.args.dpadam: # dpgrape/dpadam do their own clipping
                            if self.args.fp16 and _use_native_amp:
                                self.scaler.unscale_(optimizer)
                                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.max_grad_norm)
                            elif self.args.fp16:
                                norm = torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), self.args.max_grad_norm)
                            else:
                                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.max_grad_norm)

                        if self.args.optimizer_variant == 'signgd':
                            for n,p in model.named_parameters():
                                if p.grad is not None:
                                    p.grad = torch.sign(p.grad)

                        if transformers.is_torch_tpu_available():
                            xm.optimizer_step(optimizer)
                        elif self.args.fp16 and _use_native_amp:
                            self.scaler.step(optimizer)
                            self.scaler.update()
                        else:
                            if self._gradient_diagnostics_enabled() or self._dpsafe_signals_enabled() or self._b3_enabled() or self._b4_enabled() or self._b41_enabled() or self._b42_enabled() or self._b5_enabled() or (
                                schedule_spec is not None
                                and self.state.global_step + 1 in {99, 100, 101, 102}
                            ):
                                optimizer.original_optimizer.capture_update_diagnostics = True
                            if self._b3_enabled():
                                optimizer.original_optimizer.capture_b3_direction_stats = True
                            if self._b4_enabled():
                                optimizer.original_optimizer.capture_b4_update_factors = (
                                    self._b4_controller.should_capture(self.state.global_step + 1)
                                )
                            if self._b41_enabled():
                                optimizer.original_optimizer.capture_b4_update_factors = (
                                    self._b41_controller.should_capture(self.state.global_step + 1)
                                )
                            if self._b42_enabled():
                                optimizer.b42_capture_preadam = (
                                    self._b42_controller.should_capture(self.state.global_step + 1)
                                )
                            if self._b5_enabled():
                                optimizer.b42_capture_preadam = (
                                    self._b5_controller.should_capture(self.state.global_step + 1)
                                )
                                optimizer.b5_capture_clean_scalars = (
                                    self._b5_controller.should_capture_clean(self.state.global_step + 1)
                                )
                            if self._dpsafe_signals_enabled():
                                optimizer.original_optimizer.capture_dpsafe_signals = True
                            optimizer.step()

                        if self.args.dpgrape:
                            self._validate_ultralow_rank_tensor_shapes(optimizer)


                        scheduler.step()

                        if self.args.dpgrape or self.args.dpadam:
                            optimizer.zero_grad()
                        else:
                            model.zero_grad()
                       
                        self.state.global_step += 1
                        optimizer_step_performed = True
                        self.epoch = epoch + (step + 1) / len(epoch_iterator)
                        if self.args.dpgrape:
                            if s6.enabled(self.args):
                                s6.save_snapshot(self, model, optimizer, self.state.global_step)
                            self._validate_private_carrier_frozen_checksums_once()
                            self._log_privacy_microbatch_trace(
                                optimizer, privacy_engine
                            )
                            self._log_gradient_mechanism_diagnostic(
                                model,
                                optimizer,
                                scheduler,
                                privacy_engine,
                                logical_step_loss,
                                time.time() - logical_step_start_time,
                            )
                            self._log_dpsafe_step_signal(
                                optimizer,
                                scheduler,
                                privacy_engine,
                                logical_step_loss,
                                time.time() - logical_step_start_time,
                            )
                        if self._b3_enabled():
                            b3_pending_loss = float(logical_step_loss.detach().item())
                        if self._b4_enabled():
                            b4_pending_loss = float(logical_step_loss.detach().item())
                        if self._b41_enabled():
                            b41_pending_loss = float(logical_step_loss.detach().item())
                        if self._b42_enabled():
                            b42_pending_loss = float(logical_step_loss.detach().item())
                        if self._b5_enabled():
                            b5_pending_loss = float(logical_step_loss.detach().item())
                        self._log_experiment_step_diagnostic(
                            optimizer, logical_step_loss
                        )
                        logical_step_loss.zero_()
       

                        if (self.args.logging_steps > 0 and self.state.global_step % self.args.logging_steps == 0) or (
                            self.state.global_step == 1 and self.args.logging_first_step
                        ):
                            logs = {}
                            tr_loss_scalar = tr_loss.item()
                            logs["global_step"] = self.state.global_step
                            logs["max_memory_allocated"] = torch.cuda.max_memory_allocated()
                            logs["max_memory_reserved"] = torch.cuda.max_memory_reserved()
                            logs["time"] = time.time() - start_time
                            logs["loss"] = (tr_loss_scalar - logging_loss_scalar) / self.args.logging_steps
                            #logs["norm"] = norm.item()
                            # backward compatibility for pytorch schedulers
                            logs["learning_rate"] = (
                                scheduler.get_last_lr()[0]
                                if version.parse(torch.__version__) >= version.parse("1.4")
                                else scheduler.get_lr()[0]
                            )
                            logging_loss_scalar = tr_loss_scalar

                            logs["rank"] = self.args.local_rank

                            self.log(logs)
                            logger.info(str(logs))
                    
                    elif self.args.dpgrape or self.args.dpadam:
                        optimizer.signal_skip_step()
                        optimizer.step()
                        if self.args.dpgrape:
                            self._log_privacy_microbatch_trace(
                                optimizer, privacy_engine
                            )
                        optimizer.zero_grad()
                
                if self.args.max_steps > 0 and self.state.global_step > self.args.max_steps or (self.args.max_zo_forward_steps > 0 and self.state.zo_forward_step > self.args.max_zo_forward_steps):
                    epoch_iterator.close()
                    break

                # Log dev loss
                should_evaluate = (
                    self.state.global_step in experiment_eval_steps
                    if experiment_eval_steps is not None
                    else self.state.global_step % self.args.eval_steps == 0
                )
                if optimizer_step_performed and should_evaluate and self.state.global_step != 0:
                    eval_metrics = self.evaluate()
                    logs = {}
                    logs["global_step"] = self.state.global_step
                    logs["eval"] = eval_metrics
                    logger.info(str(logs))

                if optimizer_step_performed and self._b3_enabled():
                    if b3_pending_loss is None:
                        raise RuntimeError("B3 logical loss was not captured")
                    self._b3_controller.on_step(
                        step=int(self.state.global_step),
                        loss=b3_pending_loss,
                        scheduler=scheduler,
                        privacy_engine=privacy_engine,
                    )
                    b3_pending_loss = None

                if optimizer_step_performed and self._b4_enabled():
                    if b4_pending_loss is None:
                        raise RuntimeError("B4 logical loss was not captured")
                    b4_stop_requested = self._b4_controller.on_step(
                        step=int(self.state.global_step),
                        loss=b4_pending_loss,
                        scheduler=scheduler,
                        privacy_engine=privacy_engine,
                    )
                    b4_pending_loss = None
                    if b4_stop_requested:
                        epoch_iterator.close()
                        break

                if optimizer_step_performed and self._b41_enabled():
                    if b41_pending_loss is None:
                        raise RuntimeError("B4.1 logical loss was not captured")
                    b41_stop_requested = self._b41_controller.on_step(
                        step=int(self.state.global_step), loss=b41_pending_loss,
                        scheduler=scheduler, privacy_engine=privacy_engine,
                    )
                    b41_pending_loss = None

                if optimizer_step_performed and self._b42_enabled():
                    if b42_pending_loss is None:
                        raise RuntimeError("B4.2 logical loss was not captured")
                    b42_stop_requested = self._b42_controller.on_step(
                        step=int(self.state.global_step), loss=b42_pending_loss,
                        scheduler=scheduler, privacy_engine=privacy_engine,
                    )
                    b42_pending_loss = None

                if optimizer_step_performed and self._b5_enabled():
                    if b5_pending_loss is None:
                        raise RuntimeError("B5 logical loss was not captured")
                    b5_stop_requested = self._b5_controller.on_step(
                        step=int(self.state.global_step), loss=b5_pending_loss,
                        scheduler=scheduler, privacy_engine=privacy_engine,
                        context=self._b5_context(model, optimizer, step_iterator, train_dataloader),
                    )
                    b5_pending_loss = None

                if (
                    optimizer_step_performed
                    and self.state.global_step in experiment_checkpoint_steps
                ):
                    self._save_experiment_checkpoint(
                        model,
                        optimizer,
                        scheduler,
                        privacy_engine,
                        noise_generator,
                        projector_generator,
                        epoch,
                        step + 1,
                        epoch_start_cpu_rng_state,
                    )

                if b41_stop_requested or b42_stop_requested or b5_stop_requested:
                    epoch_iterator.close()
                    break

                if self.args.evaluate_during_training and optimizer_step_performed and should_evaluate:
                    output = self.evaluate()
                    metrics = output.metrics
                    objective = self.dev_objective(metrics)
                    if objective > self.objective:
                        logger.info("Best dev result: {}".format(objective))
                        self.objective = objective
                        # self.save_model(self.args.output_dir)

                        # Now we save this to (CPU) memory instead of disk <-- much faster
                        self.best_model_ckpt = {k: v.detach().cpu() for k, v in model.state_dict().items()}


            if b4_stop_requested or b41_stop_requested or b42_stop_requested or b5_stop_requested or self.args.max_steps > 0 and self.state.global_step >= self.args.max_steps or (self.args.max_zo_forward_steps > 0 and self.state.zo_forward_step > self.args.max_zo_forward_steps):
                # train_iterator.close()
                break
            if self.args.tpu_metrics_debug or self.args.debug:
                # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
                xm.master_print(met.metrics_report())

        if self.args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of training
            delattr(self, "_past")

        if schedule_spec is not None:
            self._finalize_phase_diagnostics(privacy_engine)
        if self._s4_audit is not None:
            self._s4_audit.finalize(optimizer, self.state.global_step)
            logger.warning("Experiment-4 actual CPU displacement and frozen checksums verified")
        if self._s5_control is not None:
            self._s5_control.finalize(self.state.global_step)
            logger.warning("Experiment-5 all actual per-step RMS checks passed")
        s6.finalize(self.args, optimizer, self.state.global_step)
        if self._b3_enabled():
            summary = self._b3_controller.finalize(privacy_engine)
            logger.warning("B3 controller finalized: %s", json.dumps(summary, sort_keys=True))
        if self._b4_enabled():
            summary = self._b4_controller.finalize(privacy_engine)
            logger.warning("B4 controller finalized: %s", json.dumps(summary, sort_keys=True))
        if self._b41_enabled():
            summary = self._b41_controller.finalize(privacy_engine)
            logger.warning("B4.1 controller finalized: %s", json.dumps(summary, sort_keys=True))
            self._cleanup_experiment_checkpoint_raw()
        if self._b42_enabled():
            summary = self._b42_controller.finalize(privacy_engine)
            logger.warning("B4.2 controller finalized: %s", json.dumps(summary, sort_keys=True))
            self._cleanup_experiment_checkpoint_raw()
        if self._b5_enabled():
            summary = self._b5_controller.finalize(
                privacy_engine,
                context=self._b5_context(model, optimizer, b5_step_iterator, train_dataloader),
            )
            logger.warning("B5 controller finalized: %s",
                           json.dumps(summary, sort_keys=True, default=str))
        logger.info("Training completed at global_step=%d", self.state.global_step)
        logger.info("\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n")
        return TrainOutput(self.state.global_step, tr_loss / self.state.global_step, metrics), self.objective


    def training_step(
        self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]], num_items_in_batch=None
    ) -> torch.Tensor:
        
        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()

        inputs = self._prepare_inputs(inputs)
    
        with self.compute_loss_context_manager():
            #loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
            loss = self.compute_loss(model, inputs)

        if self.args.n_gpu > 1:
            loss = loss.mean()  # mean() to average on multi-gpu parallel training

        del inputs
        #if (
        #    self.args.torch_empty_cache_steps is not None
        #    and self.state.global_step % self.args.torch_empty_cache_steps == 0
        #):
        #    torch.cuda.empty_cache()

        #kwargs = {}

        #self.accelerator.backward(loss, **kwargs)
        loss.backward()
        # Finally we need to normalize the loss for reporting
        if num_items_in_batch is None:
            return loss.detach() / self.args.gradient_accumulation_steps
        return loss.detach()

    """
    Difference compared to original implementation: return output instead of output.metrics (so there is also the logits)
    """
    def evaluate(self, eval_dataset: Optional[Dataset] = None) -> Dict[str, float]:
        """
        Run evaluation and returns metrics.

        The calling script will be responsible for providing a method to compute metrics, as they are
        task-dependent (pass it to the init :obj:`compute_metrics` argument).

        You can also subclass and override this method to inject custom behavior.

        Args:
            eval_dataset (:obj:`Dataset`, `optional`):
                Pass a dataset if you wish to override :obj:`self.eval_dataset`. If it is an :obj:`datasets.Dataset`,
                columns not accepted by the ``model.forward()`` method are automatically removed. It must implement
                the :obj:`__len__` method.

        Returns:
            A dictionary containing the evaluation loss and the potential metrics computed from the predictions.
        """
        python_rng_state = random.getstate()
        numpy_rng_state = np.random.get_state()
        torch_cpu_rng_state = torch.get_rng_state()
        torch_cuda_rng_state_all = torch.cuda.get_rng_state_all()
        if eval_dataset is not None and not isinstance(eval_dataset, collections.abc.Sized):
            raise ValueError("eval_dataset must implement __len__")

        eval_dataloader = self.get_eval_dataloader(eval_dataset)

        #output = self.prediction_loop(eval_dataloader, description="Evaluation")
        output = self.evaluation_loop(eval_dataloader, description="Evaluation")

        self.log(output.metrics)
        logger.info(output.metrics)

        if self.args.tpu_metrics_debug or self.args.debug:
            # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
            xm.master_print(met.metrics_report())

        random.setstate(python_rng_state)
        np.random.set_state(numpy_rng_state)
        torch.set_rng_state(torch_cpu_rng_state)
        torch.cuda.set_rng_state_all(torch_cuda_rng_state_all)
        return output
    def _dpsafe_signals_enabled(self):
        return self.args.dpsafe_signals_path not in (None, "", "disabled")

    def _gradient_diagnostics_enabled(self):
        return self.args.gradient_diagnostics_path not in (None, "", "disabled")
