"""Public/frozen state hashes; no raw private gradients or random seeds saved."""
import hashlib

def tensor_hash(p):return hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def frozen_fingerprint(net,worker):
 return dict(parameters={name:tensor_hash(p) for name,p in net.named_parameters() if not p.requires_grad},
  buffers={name:tensor_hash(p) for name,p in net.named_buffers()},
  core_projectors={b['name']:tensor_hash(worker.carrier.projectors[b['name']].proj_matrix) for b in worker.carrier.blocks if b['projected'] and not b['tail']},
  core_projector_seeds={b['name']:worker.carrier.projector_seeds[b['name']] for b in worker.carrier.blocks if b['projected'] and not b['tail']})
