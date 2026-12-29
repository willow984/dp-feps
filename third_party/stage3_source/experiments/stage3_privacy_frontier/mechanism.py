"""Fixed-capacity Bernoulli sampler and explicit one-event logical batches.

Never delegates to legacy pre_step/add_noise/scale_grad or keyed noise.
The upstream extension must support CUDA for GPU preparation/formal runs.
"""
import torch
from opacus.accountants import RDPAccountant
from opacus.optimizers.optimizer import _generate_noise
from dpgrape.privacy.optimizergrape import DPOptimizerRandomProj
from experiments.stage3_core_guard.clipping import accumulate
from .accounting import Q, CLIP, DIVISOR


class RandomStreams:
    def __init__(self, *, test_seed=None):
        self.testing = test_seed is not None
        if self.testing:
            self.sampling = torch.Generator().manual_seed(test_seed)
            self.noise = torch.Generator().manual_seed(test_seed + 1)
        else:
            import torchcsprng
            self.sampling = torchcsprng.create_random_device_generator('/dev/urandom')
            self.noise = torchcsprng.create_random_device_generator('/dev/urandom')
        if self.sampling is self.noise:
            raise RuntimeError("Sampling and noise must be independent streams")

    def sample(self, *, capacity=1024, q=Q):
        if capacity < 0 or not 0 <= q <= 1:
            raise ValueError("Invalid public capacity / inclusion probability")
        return torch.where(torch.rand(capacity, generator=self.sampling) < q)[0].tolist()

    def gaussian(self, shape, dtype, device, std):
        # Opacus secure-mode mitigation: discard one normal, sum four, divide by two.
        reference = torch.empty(shape, dtype=dtype, device='cpu' if self.testing else device)
        noise = _generate_noise(std=std, reference=reference,
                                generator=self.noise, secure_mode=not self.testing)
        return noise.to(device)


class PoissonCarrierOptimizer(DPOptimizerRandomProj):
    def __init__(self, base, *, sigma, policy, streams, allow_test=False):
        if streams.testing and not allow_test:
            raise RuntimeError("Deterministic test RNG is forbidden in formal configuration")
        super().__init__(base, noise_multiplier=sigma, max_grad_norm=CLIP,
                         expected_batch_size=DIVISOR, loss_reduction='mean')
        self.streams = streams
        self.s6_config = dict(policy=policy, beta=.9, scale=1., bound=CLIP)
        self.s6_clip_calls = 0
        self.accountant = RDPAccountant()
        self.logical_steps = 0
        self.in_batch = False
        self.batch_chunks = 0
        self._shapes = {}

    def pre_step(self, *args, **kwargs):
        raise RuntimeError("Legacy step is forbidden; use begin/accumulate/finish")

    def begin_batch(self):
        if self.in_batch:
            raise RuntimeError("Previous logical batch is unfinished")
        self.in_batch, self.batch_chunks = True, 0
        self.original_optimizer.zero_grad(set_to_none=True)
        for p in self.params:
            p.summed_grad = p.grad_sample = p.proj_grad = None

    def accumulate_chunk(self):
        if not self.in_batch:
            raise RuntimeError("No logical batch")
        accumulate(self)
        for p in self.params:
            self._shapes[p] = tuple(p.summed_grad.shape)
            p.grad_sample = None
        # p.grad on projected tensors is only an optimizer presence flag at finish.
        self.original_optimizer.zero_grad(set_to_none=True)
        self.batch_chunks += 1

    @torch.no_grad()
    def finish_batch(self):
        if not self.in_batch:
            raise RuntimeError("Duplicate/no logical batch finish")
        for p in self.params:
            projector = self.original_optimizer.state[p].get('projector')
            if p.summed_grad is None:
                # Empty draws do not run the model. Shape depends only on public
                # architecture/projector and already DP model state, not records.
                if p not in self._shapes:
                    if projector:
                        projector.generate(p.shape, p.dtype, p.device)
                    shape = tuple(projector.project(p.detach()).shape) if projector else tuple(p.shape)
                    self._shapes[p] = shape
                p.summed_grad = torch.zeros(self._shapes[p], device=p.device, dtype=p.dtype)
            noise = self.streams.gaussian(p.summed_grad.shape, p.dtype, p.device,
                                          self.noise_multiplier * CLIP)
            value = (p.summed_grad + noise) / DIVISOR
            if not torch.isfinite(value).all():
                raise RuntimeError("Nonfinite protected optimizer input")
            if projector:
                p.proj_grad = value
                p.grad = torch.zeros_like(p)  # legacy DPAdamW tests grad presence
            else:
                p.grad = value
        self.original_optimizer.step()
        self.accountant.step(noise_multiplier=self.noise_multiplier, sample_rate=Q)
        self.logical_steps += 1
        self.noise_injection_count += 1
        self.in_batch = False
        for p in self.params:
            p.summed_grad = p.grad_sample = p.proj_grad = None
        self.original_optimizer.zero_grad(set_to_none=True)

    def public_audit(self):
        events = sum(h[2] for h in self.accountant.history)
        if self.in_batch or events != self.logical_steps or events != self.noise_injection_count:
            raise RuntimeError("Logical update/noise/accountant counts disagree")
        return dict(logical_steps=self.logical_steps, noise_events=self.noise_injection_count,
                    accountant_events=events, q=Q, divisor=DIVISOR, sigma=self.noise_multiplier,
                    secure_random=not self.streams.testing,
                    implementation='independent_torchcsprng_opacus_secure_noise_on_parameter_device',
                    private_statistics_exported=False)
