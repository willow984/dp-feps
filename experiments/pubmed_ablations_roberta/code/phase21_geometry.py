"""Public geometry (Q16 / R8) and public scales for phase 21 — same recipe as prepare_phase3_geometry.py / phase19.

1. Mean of the 64 public_basis shared-vocabulary gradients (both routes merged by autograd), pretrained model,
   eval mode; eigen-decomposition of G^T G; right16 oriented; Q16 = G R16 / sqrt(lambda); R8 = R16[:, :8].
2. RoBERTa-large: the first 8 / 4 columns must equal the locked Q8 / R4 bitwise (they define H32).
3. Scales 0.1*C / q90 for H32 (check only) and H64 on the same 64 records (implicit A-gradient, A=0, eval mode).
   RoBERTa-large H32 must match the locked scale; BERT H32 must match the T4 history (relative <= 1e-4).
"""
import argparse, json, math, time
import torch
from settings import ROOT, dump, setup_torch, sha
from phase21_spec import CELLS, CONTEXT, NEW_GEOMETRY, make_job
import phase21_models as M
from phase21_engine import build


def orient(x):  # verbatim from prepare_phase3_geometry.py
    positions = x.abs().argmax(dim=0)
    return x * x[positions, torch.arange(x.shape[1])].sign()


def geometry(unit):
    cell = CELLS[unit]; name = cell['model_name']
    out = ROOT / NEW_GEOMETRY.format(model=name); out.mkdir(parents=True, exist_ok=False)
    records = M.data(name, 'public_basis')
    if len(records) != 64:
        raise RuntimeError('64 public basis records required')
    net = M.load(name, 13); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    w = M.word_weight(name, net); w.requires_grad_(True)
    versions = {n: p._version for n, p in net.named_parameters()}
    lf = M.loss_fn(name)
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
        err = float((value.double().T @ value.double() - torch.eye(value.shape[1], dtype=torch.float64)).abs().max())
        if err >= 1e-5:
            raise RuntimeError('Nonorthonormal ' + fname)
        torch.save(value, out / fname)
    if any(p._version != versions[n] for n, p in net.named_parameters()):
        raise RuntimeError('Geometry changed the model')
    cmp = None
    if cell['locked_geometry']:
        q8 = torch.load(ROOT / cell['locked_geometry'] / 'public_left_q8.pt', weights_only=True)
        r4 = torch.load(ROOT / cell['locked_geometry'] / 'public_right_r4.pt', weights_only=True)
        cmp = dict(Q8_max_abs_difference=float((q16[:, :8] - q8).abs().max()), R4_max_abs_difference=float((r8[:, :4] - r4).abs().max()),
                   bitwise_equal=bool(torch.equal(q16[:, :8], q8) and torch.equal(r8[:, :4], r4)))
        if not cmp['bitwise_equal']:
            raise RuntimeError('New geometry does not reproduce the locked Q8/R4: ' + json.dumps(cmp))
    dump(out / 'metadata.json', dict(status='complete', phase=21, unit=unit, model_name=name, accessed_split='public_basis',
         private_or_selection_or_confirmation_access=False, eigenvalues_top16=eig16.tolist(), comparison_with_locked=cmp,
         basis_sha256=sha(ROOT / M.relative_data(name, 'public_basis')),
         Q16_sha256=sha(out / 'public_left_q16.pt'), R8_sha256=sha(out / 'public_right_r8.pt')))
    del net; torch.cuda.empty_cache()
    return records, cmp


def scales(unit, records):
    cell = CELLS[unit]; name = cell['model_name']; res = {}
    for method in ('H32', 'H64'):
        net = M.load(name, 13); net.eval()
        eng = build(net, make_job(unit, method, 'public', 'V1', 13, scale=1.), M.loss_fn(name))
        norms = [float(eng.carrier.raw_gradient(r)[eng.mask].double().norm()) for r in records]
        q90 = float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear'))
        res[method] = dict(q90_tail_norm=q90, scale=.1 * CONTEXT['C'] / q90, public_record_tail_gradient_norms=norms)
        del eng, net; torch.cuda.empty_cache()
    rel = abs(res['H32']['scale'] - cell['H32_scale']) / cell['H32_scale']
    if rel > 1e-4:
        raise RuntimeError(f'H32 scale {res["H32"]["scale"]} differs from the reference {cell["H32_scale"]} (rel {rel})')
    receipt = dict(status='complete', phase=21, unit=unit, model_name=name,
                   rule='0.1*C/q90 of per-record vocabulary-group gradient norm (implicit A-gradient), linear quantile, 64 public_basis, A=0, eval',
                   H32_reference_scale=cell['H32_scale'], H32_recomputed_scale=res['H32']['scale'], H32_relative_difference=rel,
                   training_scales=dict(H64=res['H64']['scale']), methods=res,
                   private_or_selection_or_confirmation_access=False)
    dump(ROOT / f'records/scale_phase21_{unit}.json', receipt)
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--unit', choices=sorted(CELLS), required=True); a = p.parse_args()
    setup_torch(); torch.cuda.set_device(0)
    t = time.monotonic(); recs, cmp = geometry(a.unit); rc = scales(a.unit, recs)
    print('GEOMETRY_SCALE_COMPLETE', a.unit, 'locked_cmp', cmp, 'H32 rel diff', rc['H32_relative_difference'],
          'H64 scale', rc['training_scales']['H64'], 'q90 H32/H64', rc['methods']['H32']['q90_tail_norm'], rc['methods']['H64']['q90_tail_norm'],
          'sec %.0f' % (time.monotonic() - t), flush=True)
