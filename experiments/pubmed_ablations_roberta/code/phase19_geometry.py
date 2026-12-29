"""Public geometry with 16 left / 16 right directions: same recipe as prepare_phase3_geometry.py.

Mean of the 64 public_basis shared-vocabulary gradients (both routes merged by autograd),
pretrained model in eval mode; eigen-decomposition of G^T G; right16 oriented;
Q16 = G R16 / sqrt(lambda); saves Q16 (V x 16) and R8 = R16[:, :8].
Also compares Q16[:, :8] / R16[:, :4] with the locked historical Q8 / R4.
"""
import argparse, math, time
import torch

from settings import ROOT, dump, model, setup_torch, sha
from phase16_tasks import data, loss_fn, relative_data
from phase19_spec import CELLS, NEW_GEOMETRY


def orient(x):  # verbatim from prepare_phase3_geometry.py
    positions = x.abs().argmax(dim=0)
    return x * x[positions, torch.arange(x.shape[1])].sign()


def run(unit):
    cell = CELLS[unit]; task = cell['task']
    out = ROOT / NEW_GEOMETRY.format(task=task); out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    records = data(task, 'roberta-base', 'public_basis')
    if len(records) != 64:
        raise RuntimeError('Direction set must have 64 public records')
    net = model(13, model_name='roberta-base'); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    weight = net.roberta.embeddings.word_embeddings.weight; weight.requires_grad_(True)
    versions = {n: p._version for n, p in net.named_parameters()}
    lf = loss_fn(task)
    acc = torch.zeros(tuple(weight.shape), dtype=torch.float64, device='cpu')
    for r in records:
        g, = torch.autograd.grad(lf(net, r), (weight,), allow_unused=False)
        if not torch.isfinite(g).all():
            raise RuntimeError('Nonfinite public gradient')
        acc.add_(g.detach().double().cpu())
    acc.div_(64); gram = acc.T @ acc
    eig, vectors = torch.linalg.eigh(gram); idx = torch.argsort(eig, descending=True)[:16]; eig16 = eig[idx]
    if float(eig16[-1]) <= 0 or not torch.isfinite(eig16).all():
        raise RuntimeError('Public mean cannot support rank 16')
    right16 = orient(vectors[:, idx])
    q16 = (acc @ right16 / eig16.sqrt()[None, :]).float().contiguous()
    r8 = right16[:, :8].float().contiguous()
    for name, value in (('public_left_q16.pt', q16), ('public_right_r8.pt', r8)):
        err = float((value.double().T @ value.double() - torch.eye(value.shape[1], dtype=torch.float64)).abs().max())
        if err >= 1e-5 or not torch.isfinite(value).all():
            raise RuntimeError('Nonorthonormal public direction ' + name)
        torch.save(value, out / name)
    if any(p._version != versions[n] for n, p in net.named_parameters()):
        raise RuntimeError('Geometry changed the model')
    locked = ROOT / cell['locked_geometry']
    q8 = torch.load(locked / 'public_left_q8.pt', map_location='cpu', weights_only=True).double()
    r4 = torch.load(locked / 'public_right_r4.pt', map_location='cpu', weights_only=True).double()
    cmp = {}
    for name, new, old in (('Q8', q16[:, :8].double(), q8), ('R4', r8[:, :4].double(), r4)):
        cos = (new * old).sum(0) / (new.norm(dim=0) * old.norm(dim=0))
        cmp[name] = dict(max_abs_difference=float((new - old).abs().max()),
                         column_angles_degrees=[math.degrees(math.acos(min(1., abs(float(c))))) for c in cos],
                         column_cosines=[float(c) for c in cos])
    receipt = dict(status='complete', phase=19, unit=unit, task=task, model_name='roberta-base',
                   accessed_split='public_basis', private_or_selection_or_confirmation_access=False,
                   rule='SVD of unweighted mean canonical shared-vocabulary gradient; left16/right8 (prepare_phase3_geometry recipe)',
                   eigenvalues_top16=eig16.tolist(), comparison_with_locked=cmp,
                   basis_sha256=sha(ROOT / relative_data(task, 'roberta-base', 'public_basis')),
                   model_sha256=sha(ROOT / 'vendor/pretrained_model/model.safetensors'),
                   Q16_sha256=sha(out / 'public_left_q16.pt'), R8_sha256=sha(out / 'public_right_r8.pt'),
                   elapsed_seconds=time.monotonic() - started)
    dump(out / 'metadata.json', receipt)
    worst = max(max(v['column_angles_degrees']) for v in cmp.values())
    print('GEOMETRY_COMPLETE', unit, task, 'max angle vs locked (deg)', worst,
          'max abs diff', {k: v['max_abs_difference'] for k, v in cmp.items()}, flush=True)
    if worst > 1.:
        raise RuntimeError('New geometry disagrees with the locked Q8/R4 by more than 1 degree; stop and register')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--unit', choices=sorted(CELLS), required=True)
    a = p.parse_args(); setup_torch(); torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(1., 24 * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
    run(a.unit)
