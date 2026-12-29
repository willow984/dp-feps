"""Public directions and public scales for phase 22 (public_basis records only; refuses to overwrite).

A, B (SST-2 / MNLI, RoBERTa-large): Q16 / R8 by the phase-3/19/21 recipe (mean of the 64 public_basis shared-vocabulary
      gradients, eval mode, eigen-decomposition of G^T G, oriented); the first 8 / 4 columns are compared with the locked
      H32 Q8 / R4 (stop if any column differs by more than 1 degree).
C, D (PubMed, RoBERTa-large / BERT): the phase-21 Q16 / R8 are reused (hash-checked).
E (PubMed, RoBERTa-base): R32 = QR of N(0,1) matrices from public generator seeds 52000+seed (V x 8) and
      53000+seed (h x 4), one basis per run seed; W32 = top-8 left / top-4 right singular vectors of the pretrained
      tied embedding E0 (oriented), i.e. LoRA-XS-style weight directions.
Scales: s = 0.1*C / q90 of the per-record vocabulary-group gradient norm (implicit A-gradient) on the 64 public_basis
records, pretrained model, A=0, eval mode; H32 is recomputed as a check against its locked/historical value.
"""
import argparse, json, math, time
import torch
from settings import ROOT, dump, setup_torch, sha
from phase22_spec import CELLS, TASKS, FORMAL_SEEDS, make_job
import phase22_models as M
from phase22_engine import build


def orient(x):  # verbatim from prepare_phase3_geometry.py
    positions = x.abs().argmax(dim=0)
    return x * x[positions, torch.arange(x.shape[1])].sign()


def check_orthonormal(value, name):
    err = float((value.double().T @ value.double() - torch.eye(value.shape[1], dtype=torch.float64)).abs().max())
    if err >= 1e-5 or not torch.isfinite(value).all():
        raise RuntimeError('Nonorthonormal ' + name)
    return err


def public_geometry(unit):
    cell = CELLS[unit]; task, name = cell['task'], cell['model_name']
    out = ROOT / cell['new_geometry']; out.mkdir(parents=True, exist_ok=False)
    records = M.data(task, name, 'public_basis')
    if len(records) != 64:
        raise RuntimeError('64 public basis records required')
    net = M.load(name, 13); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    w = M.word_weight(name, net); w.requires_grad_(True)
    versions = {n: p._version for n, p in net.named_parameters()}
    lf = M.loss_fn(task, name)
    acc = torch.zeros(tuple(w.shape), dtype=torch.float64)
    for r in records:
        g, = torch.autograd.grad(lf(net, r), (w,))
        if not torch.isfinite(g).all():
            raise RuntimeError('Nonfinite public gradient')
        acc.add_(g.detach().double().cpu())
    acc.div_(64); gram = acc.T @ acc
    eig, vec = torch.linalg.eigh(gram); idx = torch.argsort(eig, descending=True)[:16]; eig16 = eig[idx]
    if float(eig16[-1]) <= 0:
        raise RuntimeError('Public mean cannot support rank 16')
    right16 = orient(vec[:, idx])
    q16 = (acc @ right16 / eig16.sqrt()[None, :]).float().contiguous(); r8 = right16[:, :8].float().contiguous()
    for fname, value in (('public_left_q16.pt', q16), ('public_right_r8.pt', r8)):
        check_orthonormal(value, fname); torch.save(value, out / fname)
    if any(p._version != versions[n] for n, p in net.named_parameters()):
        raise RuntimeError('Geometry changed the model')
    q8 = torch.load(ROOT / cell['locked_geometry'] / 'public_left_q8.pt', weights_only=True)
    r4 = torch.load(ROOT / cell['locked_geometry'] / 'public_right_r4.pt', weights_only=True)
    cmp = dict(bitwise_equal=bool(torch.equal(q16[:, :8], q8) and torch.equal(r8[:, :4], r4)))
    for label, new, old in (('Q8', q16[:, :8].double(), q8.double()), ('R4', r8[:, :4].double(), r4.double())):
        cos = (new * old).sum(0) / (new.norm(dim=0) * old.norm(dim=0))
        cmp[label] = dict(max_abs_difference=float((new - old).abs().max()),
                          max_angle_degrees=max(math.degrees(math.acos(min(1., abs(float(c))))) for c in cos))
    if max(cmp['Q8']['max_angle_degrees'], cmp['R4']['max_angle_degrees']) > 1.:
        raise RuntimeError('New geometry disagrees with the locked Q8/R4: ' + json.dumps(cmp))
    dump(out / 'metadata.json', dict(status='complete', phase=22, unit=unit, task=task, model_name=name,
         accessed_split='public_basis', private_or_selection_or_confirmation_access=False, eigenvalues_top16=eig16.tolist(),
         comparison_with_locked=cmp, basis_sha256=sha(ROOT / M.relative_data(task, name, 'public_basis')),
         Q16_sha256=sha(out / 'public_left_q16.pt'), R8_sha256=sha(out / 'public_right_r8.pt')))
    del net; torch.cuda.empty_cache()
    return cmp


def reused_geometry(unit):
    g = ROOT / CELLS[unit]['new_geometry']; meta = json.loads((g / 'metadata.json').read_text())
    for fname, key in (('public_left_q16.pt', 'Q16_sha256'), ('public_right_r8.pt', 'R8_sha256')):
        if sha(g / fname) != meta[key]:
            raise RuntimeError('Reused geometry hash ' + fname)
    return dict(reused_from='phase 21', Q16_sha256=meta['Q16_sha256'], R8_sha256=meta['R8_sha256'])


def direction_controls(unit):
    """R32 (random, per seed) and W32 (weight SVD of E0) for unit E; all files are public functions of public inputs."""
    cell = CELLS[unit]; out = ROOT / cell['new_geometry']; out.mkdir(parents=True, exist_ok=False)
    net = M.load(cell['model_name'], 13); e0 = M.word_weight(cell['model_name'], net).detach().double().cpu()
    v, h = e0.shape; info = dict(random={}, weight_svd={})
    for seed in FORMAL_SEEDS:   # the public candidates use the R13 basis
        gq = torch.Generator().manual_seed(52000 + seed); gr = torch.Generator().manual_seed(53000 + seed)
        q = torch.linalg.qr(torch.randn(v, 8, generator=gq, dtype=torch.float64))[0].float().contiguous()
        r = torch.linalg.qr(torch.randn(h, 4, generator=gr, dtype=torch.float64))[0].float().contiguous()
        for fname, value in ((f'random_left_q8_s{seed}.pt', q), (f'random_right_r4_s{seed}.pt', r)):
            check_orthonormal(value, fname); torch.save(value, out / fname)
        info['random'][str(seed)] = dict(generator_seeds=[52000 + seed, 53000 + seed],
                                         Q_sha256=sha(out / f'random_left_q8_s{seed}.pt'), R_sha256=sha(out / f'random_right_r4_s{seed}.pt'))
    u, s, vh = torch.linalg.svd(e0, full_matrices=False)
    q = orient(u[:, :8]).float().contiguous(); r = orient(vh[:4].T).float().contiguous()
    for fname, value in (('weight_svd_left_q8.pt', q), ('weight_svd_right_r4.pt', r)):
        check_orthonormal(value, fname); torch.save(value, out / fname)
    locked_q = torch.load(ROOT / cell['locked_geometry'] / 'public_left_q8.pt', weights_only=True).double()
    locked_r = torch.load(ROOT / cell['locked_geometry'] / 'public_right_r4.pt', weights_only=True).double()

    def overlap(a, b):  # mean squared cosine of principal angles = ||A^T B||_F^2 / min(dims)
        return float((a.double().T @ b).pow(2).sum() / min(a.shape[1], b.shape[1]))
    info['weight_svd'] = dict(top_singular_values=s[:8].tolist(), Q_sha256=sha(out / 'weight_svd_left_q8.pt'),
                              R_sha256=sha(out / 'weight_svd_right_r4.pt'),
                              subspace_overlap_with_public_gradient=dict(Q=overlap(q, locked_q), R=overlap(r, locked_r)))
    info['random']['13']['subspace_overlap_with_public_gradient'] = dict(
        Q=overlap(torch.load(out / 'random_left_q8_s13.pt', weights_only=True), locked_q),
        R=overlap(torch.load(out / 'random_right_r4_s13.pt', weights_only=True), locked_r))
    dump(out / 'metadata.json', dict(status='complete', phase=22, unit=unit, model_name=cell['model_name'],
         rule='R32: QR of N(0,1) with torch.Generator seeds 52000+seed / 53000+seed (float64 -> float32); '
              'W32: oriented top-8 left / top-4 right singular vectors of pretrained E0 (float64 SVD)',
         private_or_selection_or_confirmation_access=False, embedding_shape=[v, h], **info))
    del net; torch.cuda.empty_cache()
    return info


def scale_for(unit, method, seed, records):
    cell = CELLS[unit]; task, name = cell['task'], cell['model_name']
    net = M.load(name, 13); net.eval()
    eng = build(net, make_job(unit, method, 'public', 'V1', 13, scale=1.) if seed == 13 else
                dict(make_job(unit, method, 'formal', 'V1', seed, scale=1.), stage='public'), M.loss_fn(task, name))
    norms = [float(eng.carrier.raw_gradient(r)[eng.mask].double().norm()) for r in records]
    q90 = float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear'))
    if not q90 > 0:
        raise RuntimeError('Invalid q90')
    del eng, net; torch.cuda.empty_cache()
    return dict(q90_tail_norm=q90, scale=.1 * TASKS[task]['C'] / q90, public_record_tail_gradient_norms=norms)


def scales(unit, geometry_info):
    out = ROOT / f'records/scale_phase22_{unit}.json'
    if out.exists():
        raise RuntimeError('Scale receipt exists; refusing overwrite')
    cell = CELLS[unit]; records = M.data(cell['task'], cell['model_name'], 'public_basis'); res = {}
    res['H32'] = scale_for(unit, 'H32', 13, records)
    rel = abs(res['H32']['scale'] - cell['H32_scale']) / cell['H32_scale']
    if rel > 1e-4:
        raise RuntimeError(f'H32 scale {res["H32"]["scale"]} differs from the reference {cell["H32_scale"]} (rel {rel})')
    training = {}
    for method in cell['methods']:
        if method == 'H32':
            training['H32'] = cell['H32_scale']        # locked value, as in every earlier H32 run
        elif method == 'R32':
            res['R32'] = {str(s): scale_for(unit, 'R32', s, records) for s in FORMAL_SEEDS}
            training['R32'] = {s: v['scale'] for s, v in res['R32'].items()}
        else:
            res[method] = scale_for(unit, method, 13, records); training[method] = res[method]['scale']
    extra = {}
    if unit in ('C', 'D'):   # H64 must reproduce the phase-21 receipt
        ref = json.loads((ROOT / f"records/scale_phase21_{'A' if unit == 'C' else 'B'}.json").read_text())['training_scales']['H64']
        res['H64'] = scale_for(unit, 'H64', 13, records)
        extra = dict(H64_phase21_scale=ref, H64_recomputed_scale=res['H64']['scale'],
                     H64_relative_difference=abs(res['H64']['scale'] - ref) / ref)
        if extra['H64_relative_difference'] > 1e-4:
            raise RuntimeError('H64 scale does not reproduce phase 21: ' + json.dumps(extra))
    receipt = dict(status='complete', phase=22, unit=unit, task=cell['task'], model_name=cell['model_name'], C=TASKS[cell['task']]['C'],
                   rule='0.1*C/q90 of per-record vocabulary-group gradient norm (implicit A-gradient), linear quantile, '
                        '64 public_basis, pretrained model, A=0, eval mode',
                   H32_reference_scale=cell['H32_scale'], H32_recomputed_scale=res['H32']['scale'], H32_relative_difference=rel,
                   training_scales=training, methods=res, geometry=geometry_info, **extra,
                   basis_sha256=sha(ROOT / M.relative_data(cell['task'], cell['model_name'], 'public_basis')),
                   private_or_selection_or_confirmation_access=False)
    dump(out, receipt)
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--unit', choices=sorted(CELLS), required=True); a = p.parse_args()
    setup_torch(); torch.cuda.set_device(0); t = time.monotonic()
    torch.cuda.set_per_process_memory_fraction(min(1., 24 * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
    if a.unit in ('A', 'B'):
        info = public_geometry(a.unit)
    elif a.unit in ('C', 'D'):
        info = reused_geometry(a.unit)
    else:
        info = direction_controls(a.unit)
    rc = scales(a.unit, info)
    print('GEOMETRY_SCALE_COMPLETE', a.unit, 'H32 rel', rc['H32_relative_difference'], 'training', rc['training_scales'],
          'sec %.0f' % (time.monotonic() - t), flush=True)
