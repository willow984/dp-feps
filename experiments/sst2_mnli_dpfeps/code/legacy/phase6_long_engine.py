"""Audited fixed-horizon extension of experiments 08, 10 and 13.

All noise multipliers are supplied by the declared job, never inherited from
the 64-update runs. The H32/W query is identical; only their Gaussian scales
differ. F removes the shared vocabulary from the active parameter inventory.
"""
import math
import torch
from dual_privacy import ball, CC, CT
from fields import raw_view
from lr_contract import learning_rate


def apply_logical_rate(worker):
    # One call at begin_step, never inside a group/block update or refresh.
    if not hasattr(worker, 'lr_row'):
        return  # Legacy synthetic workers without a schedule.
    step = worker.step_count + 1
    value = learning_rate(worker.lr_row, step)
    worker.lr_logical_step, worker.current_learning_rate = step, value
    if hasattr(worker, 'optimizer'):
        worker.optimizer.rates[False] = value
        tail_rate = worker.lr_row['tail_learning_rate']
        if worker.lr_row.get('scale_tail_learning_rate', False) and tail_rate is not None:
            tail_rate = learning_rate(dict(worker.lr_row, learning_rate=tail_rate), step)
        # F has no tail coordinates; retain a finite unused optimizer rate.
        worker.optimizer.rates[True] = float(tail_rate or value)
    else:
        worker.engine.lr = value


def rate_event(worker):
    if not hasattr(worker, 'lr_row'):
        return {}
    return dict(lr_logical_step=worker.lr_logical_step,
                learning_rate=worker.current_learning_rate,
                initial_learning_rate=learning_rate(worker.lr_row, 1),
                base_learning_rate=worker.lr_row['learning_rate'],
                tail_learning_rate=(worker.optimizer.rates[True] if hasattr(worker, 'optimizer')
                    and worker.lr_row.get('scale_tail_learning_rate', False)
                    and bool(worker.mask.any()) else worker.lr_row['tail_learning_rate']),
                candidate=worker.lr_row['candidate'], schedule=worker.lr_row['schedule'])

TAIL_METHODS = {'F', 'H32', 'Ew', 'W'}
BASELINE_METHODS = {'DP_SGD', 'DP_ADAM', 'DP_GRAPE'}


def noise_scales(method, sigma, clip=.5):
    clip=float(clip)
    if not math.isfinite(clip) or clip<=0:raise ValueError("Positive finite clipping cap required")
    factor=clip/.5
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('A positive calibrated noise multiplier is required')
    if method == 'W':
        return sigma * CC * factor / math.sqrt(15/16), sigma * CT * factor / math.sqrt(1/16)
    if method == 'F':
        return sigma * clip, None
    if method in TAIL_METHODS:
        return sigma * clip, sigma * clip
    raise ValueError(method)


def clipped_query(raw, tail_mask, method, tail_scale, clip=.5):
    clip=float(clip)
    if not math.isfinite(clip) or clip<=0:raise ValueError("Positive finite clipping cap required")
    core_cap=CC*(clip/.5);tail_cap=CT*(clip/.5)
    """Double-precision per-record query used by H32, W and F in round 13."""
    if method not in {'H32', 'W', 'F'}:
        raise ValueError(method)
    if raw.shape != tail_mask.shape or tail_mask.dtype != torch.bool:
        raise ValueError('Carrier mask differs')
    value = raw.double()
    value[~tail_mask] = ball(value[~tail_mask], clip if method == 'F' else core_cap)
    if bool(tail_mask.any()):
        if method == 'F':
            raise ValueError('Frozen carrier must not contain tail coordinates')
        if not math.isfinite(tail_scale) or tail_scale <= 0:
            raise ValueError('A positive public scale is required')
        value[tail_mask] = ball(value[tail_mask] * tail_scale, tail_cap)
    if not bool(torch.isfinite(value).all()) or float(value.norm()) > clip:
        raise RuntimeError('Per-record norm exceeds the privacy contract')
    return value


class TailEngine:
    def __init__(self, net, row, loss_fn=None):
        from h32_reference import Carrier, Adam
        self.model, self.method = net, row['method']
        self.sigma = float(row['sigma'])
        self.divisor = row.get('divisor', 256)
        self.record_view = (lambda r:r) if loss_fn is not None else (lambda r:raw_view(r))
        self.core_noise, self.tail_noise = noise_scales(self.method, self.sigma, row.get("C",.5))
        arm = 'H32' if self.method == 'W' else self.method
        self.carrier = Carrier(net, row['seed'], arm, tail_scale=float(row['tail_scale']),
            geometry_dir=row.get('geometry_dir'), dynamic_inventory=row.get('dynamic_inventory', False),loss_fn=loss_fn)
        self.optimizer = Adam(self.carrier, row['learning_rate'], row['tail_learning_rate'],divisor=self.divisor)
        self.lr_row = row
        self.mask = self.carrier.tail_mask
        self.device = self.mask.device
        self.total_coordinates = int(self.mask.numel())
        self.parameter_coordinates = sum(p.numel() for p in self.carrier.active)
        self.sums, self.step_count = None, 0
        core = (self.carrier.expected_core_coordinates if self.carrier.dynamic_inventory else 264537)
        tail = {'F': 0, 'H32': 32, 'W': 32,
                'Ew': net.roberta.embeddings.word_embeddings.weight.numel()}[self.method]
        if self.total_coordinates != core+tail:
            raise RuntimeError('Canonical coordinate inventory changed')

    def manifest(self):
        return self.carrier.manifest()

    def record_query(self, record, dropout_seed):
        torch.manual_seed(int(dropout_seed))
        # Preserve the original Ew FP32 scale/clip and FP64 accumulation. The
        # H32/F/W branch follows the round-13 double clipping convention.
        if self.method == 'Ew':
            if self.lr_row.get('C',.5)!=.5:raise RuntimeError('Nonlegacy Ew clip unsupported; outside stage6 scope')
            return self.carrier.gradient(self.record_view(record)).double()
        raw = self.carrier.raw_gradient(self.record_view(record))
        return clipped_query(raw, self.mask, self.method, self.carrier.tail_scale, getattr(self,'lr_row',{}).get("C",.5))

    def begin_step(self):
        if self.sums is not None:
            raise RuntimeError('Uncommitted logical step')
        self.carrier.check_frozen()
        apply_logical_rate(self)
        self.sums = torch.zeros(self.total_coordinates, device=self.device, dtype=torch.float64)

    def accumulate(self, record, dropout_seed):
        if self.sums is None:
            raise RuntimeError('Call begin_step first')
        self.sums.add_(self.record_query(record, dropout_seed))

    @torch.no_grad()
    def finish_step(self, streams):
        if self.sums is None:
            raise RuntimeError('No logical step')
        self.carrier.check_frozen()
        divisor=getattr(self,'divisor',256)
        for tail, std in [(False, self.core_noise), (True, self.tail_noise)]:
            if std is None:
                continue
            mask = self.mask if tail else ~self.mask
            noise = streams.noise((int(mask.sum()),), self.device, std, tail=tail)
            if noise.shape != self.sums[mask].shape:
                raise RuntimeError('Gaussian shape mismatch')
            self.sums[mask] += noise
            self.optimizer.update(self.sums, tail=tail, divisor=divisor)
        self.sums = None
        self.step_count += 1
        self.carrier.check_frozen()
        if self.optimizer.state[False]['count'] != self.step_count:
            raise RuntimeError('Core optimizer clock differs')
        if self.optimizer.state[True]['count'] != (0 if self.method == 'F' else self.step_count):
            raise RuntimeError('Tail optimizer clock differs')
        info = dict(gaussian_events=1, core_noise_events=1,
                    tail_noise_events=int(self.tail_noise is not None),
                    optimizer_step=self.step_count, divisor=divisor,
                    noise_multiplier=self.sigma, noise_core=self.core_noise,
                    projection_refreshed=False)
        if self.tail_noise is not None:
            info['noise_tail'] = self.tail_noise
        info.update(rate_event(self))
        return info

    def check_frozen(self):
        self.carrier.check_frozen()

    def after_reload(self):
        self.carrier.refresh_frozen_versions()
        self.carrier.check_frozen()


class BaselineAdapter:
    def __init__(self, net, row, refresh_every=100, loss_fn=None):
        from baseline_engine import BaselineEngine
        from pubmed_v1.mlm import mlm_record_loss
        self.model, self.method, self.sigma = net, row['method'], float(row['sigma'])
        self.lr_row = row
        self.divisor = row.get('divisor', 256)
        self.engine = BaselineEngine(net, self.method, row['seed'], rank=16,
            lr=float(row['learning_rate']), betas=(.9**4, .999**4), eps=1e-8,
            clip=float(row.get("C",.5)), loss_fn=loss_fn or (lambda n, r: mlm_record_loss(n, raw_view(r))),
            accumulation_dtype=torch.float64, public_diagnostics=False,
            adam_convention='legacy', refresh_every=refresh_every)
        self.total_coordinates = self.engine.total_coordinates
        self.parameter_coordinates = self.engine.parameter_coordinates
        self.device = self.engine.device
        self.frozen_versions = {n: p._version for n, p in net.named_parameters() if not p.requires_grad}
        if row.get('dynamic_inventory', False):
            from model_inventory import roberta_inventory
            inventory = roberta_inventory(net)
            expected = inventory['grape_coordinates'] if self.method == 'DP_GRAPE' else inventory['full_coordinates']
            expected_blocks = inventory['blocks']
            if self.parameter_coordinates != inventory['full_coordinates']:
                raise RuntimeError('Baseline physical parameter inventory differs')
            if sum(b['projected'] for b in self.engine.blocks) != (inventory['projected_blocks'] if self.method == 'DP_GRAPE' else 0):
                raise RuntimeError('Baseline projected block inventory differs')
        else:
            expected = 41532249 if self.method == 'DP_GRAPE' else 124697433
            expected_blocks = 202
        if self.total_coordinates != expected or len(self.engine.blocks) != expected_blocks:
            raise RuntimeError('Baseline parameter inventory differs')

    @property
    def step_count(self):
        return self.engine.step_count

    def manifest(self):
        return self.engine.manifest()

    def begin_step(self):
        self.check_frozen()
        if self.engine.sums is not None:
            raise RuntimeError('Uncommitted logical step')
        apply_logical_rate(self)
        self.engine.begin_step()

    def accumulate(self, record, dropout_seed):
        torch.manual_seed(int(dropout_seed))
        self.engine.accumulate(record)

    def finish_step(self, streams):
        info = self.engine.finish_step(streams, sigma=self.sigma, divisor=self.divisor)
        info['divisor'] = self.divisor
        info.update(rate_event(self))
        self.check_frozen()
        return info

    def check_frozen(self):
        actual = dict(self.model.named_parameters())
        if any(actual[n]._version != v for n, v in self.frozen_versions.items()):
            raise RuntimeError('Excluded baseline parameter changed')

    def after_reload(self):
        actual = dict(self.model.named_parameters())
        self.frozen_versions = {n: actual[n]._version for n in self.frozen_versions}
        self.check_frozen()


def build(net, row, *, refresh_every=100, loss_fn=None):
    if row['method'] in TAIL_METHODS:
        return TailEngine(net, row, loss_fn=loss_fn)
    if row['method'] in BASELINE_METHODS:
        return BaselineAdapter(net, row, refresh_every=refresh_every,loss_fn=loss_fn)
    if row['method']=='DP_LORA':
        from dp_lora import LoRAEngine
        return LoRAEngine(net,row,loss_fn)
    raise ValueError('Unknown mechanism: ' + row['method'])
