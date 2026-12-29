"""Public H32 geometry for GPT-2 per task: same recipe as prepare_phase3_geometry.py.

Mean of the 64 public_basis tied-vocabulary gradients (both routes merged by
autograd), eigen-decomposition of G^T G, right8 oriented, Q = G R8 / sqrt(lambda),
R = R8[:, :4]; scale = 0.05 / q90(||Q^T G_i R||). Eval mode, pretrained model.
"""
import argparse, time
import torch

from settings import ROOT, dump, setup_torch, sha
from phase18_model import load, WORD
from phase18_tasks import data, loss_fn, relative_data


def orient(x):
    positions = x.abs().argmax(dim=0)
    return x * x[positions, torch.arange(x.shape[1])].sign()


def run(task):
    out = ROOT / f'data/geometry/{task}'
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    records = data(task, 'public_basis')
    if len(records) != 64:
        raise RuntimeError('64 public basis records required')
    net = load(13); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    weight = net.transformer.wte.weight; weight.requires_grad_(True)
    versions = {n: p._version for n, p in net.named_parameters()}
    lf = loss_fn(task)
    acc = torch.zeros(tuple(weight.shape), dtype=torch.float64)
    for r in records:
        g, = torch.autograd.grad(lf(net, r), (weight,))
        if not torch.isfinite(g).all():
            raise RuntimeError('Nonfinite public gradient')
        acc.add_(g.detach().double().cpu())
    acc.div_(64); gram = acc.T @ acc
    eig, vectors = torch.linalg.eigh(gram); idx = torch.argsort(eig, descending=True)[:8]; eig8 = eig[idx]
    if float(eig8[-1]) <= 0:
        raise RuntimeError('Public mean cannot support rank 8')
    right8 = orient(vectors[:, idx])
    q = (acc @ right8 / eig8.sqrt()[None, :]).float().contiguous(); r = right8[:, :4].float().contiguous()
    for name, value in (('public_left_q8.pt', q), ('public_right_r4.pt', r)):
        err = float((value.double().T @ value.double() - torch.eye(value.shape[1], dtype=torch.float64)).abs().max())
        if err >= 1e-5:
            raise RuntimeError('Nonorthonormal public direction')
        torch.save(value, out / name)
    norms = []
    for rec in records:
        g, = torch.autograd.grad(lf(net, rec), (weight,))
        norms.append(float((q.double().T @ (g.detach().double().cpu() @ r.double())).norm()))
    if any(p._version != versions[n] for n, p in net.named_parameters()):
        raise RuntimeError('Geometry changed the model')
    q90 = float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear'))
    receipt = dict(status='complete', phase=18, task=task, model='gpt2', accessed_split='public_basis',
                   private_or_selection_or_confirmation_access=False,
                   rule='SVD of unweighted mean tied-vocabulary gradient; left8/right4 (prepare_phase3_geometry recipe)',
                   clipping_scale_rule='0.05/q90(||Q^T G_i R||), linear quantile', q90_tail_norm=q90, scale=.05 / q90,
                   public_record_tail_gradient_norms=norms, eigenvalues_top8=eig8.tolist(),
                   basis_sha256=sha(ROOT / relative_data(task, 'public_basis')),
                   model_sha256=sha(ROOT / 'materials/models/gpt2/model.safetensors'),
                   Q_sha256=sha(out / 'public_left_q8.pt'), R_sha256=sha(out / 'public_right_r4.pt'),
                   elapsed_seconds=time.monotonic() - started)
    dump(out / 'metadata.json', receipt)
    print('GEOMETRY_COMPLETE', task, 'scale', receipt['scale'], 'q90', q90, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--task', choices=['E2E', 'PMC'], required=True)
    a = p.parse_args(); setup_torch(); torch.cuda.set_device(0); run(a.task)
