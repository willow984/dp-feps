"""Phase 23 direction controls for PubMed / RoBERTa-large (C) and BERT-base (D); same rules as phase-22 unit E.

R32 = QR of N(0,1) matrices with public generator seeds 52000+seed (V x 8) / 53000+seed (h x 4), one basis per run
seed (public candidates use the R13 basis); W32 = oriented top-8 left / top-4 right singular vectors of the pretrained
tied embedding E0. Scales 0.1*C/q90 on the 64 public_basis records (A=0, eval); H32 recomputed as a check.
Refuses to overwrite.
"""
import argparse, json, time
import torch
from settings import ROOT, dump, setup_torch, sha
from phase23_spec import CELLS, TASKS, FORMAL_SEEDS, make_job
import phase22_models as M
from phase23_engine import build
from phase22_geometry import orient, check_orthonormal


def public_h32_basis(cell):
    if cell['locked_geometry']:
        g = ROOT / cell['locked_geometry']
        return (torch.load(g / 'public_left_q8.pt', weights_only=True).double(),
                torch.load(g / 'public_right_r4.pt', weights_only=True).double())
    g = ROOT / cell['H32_geometry']
    return (torch.load(g / 'public_left_q16.pt', weights_only=True)[:, :8].double(),
            torch.load(g / 'public_right_r8.pt', weights_only=True)[:, :4].double())


def overlap(a, b):
    return float((a.double().T @ b).pow(2).sum() / min(a.shape[1], b.shape[1]))


def direction_controls(unit):
    cell = CELLS[unit]; out = ROOT / cell['new_geometry']; out.mkdir(parents=True, exist_ok=False)
    net = M.load(cell['model_name'], 13); e0 = M.word_weight(cell['model_name'], net).detach().double().cpu()
    v, h = e0.shape; lq, lr = public_h32_basis(cell); info = dict(random={}, weight_svd={})
    for seed in FORMAL_SEEDS:
        gq = torch.Generator().manual_seed(52000 + seed); gr = torch.Generator().manual_seed(53000 + seed)
        q = torch.linalg.qr(torch.randn(v, 8, generator=gq, dtype=torch.float64))[0].float().contiguous()
        r = torch.linalg.qr(torch.randn(h, 4, generator=gr, dtype=torch.float64))[0].float().contiguous()
        for fname, value in ((f'random_left_q8_s{seed}.pt', q), (f'random_right_r4_s{seed}.pt', r)):
            check_orthonormal(value, fname); torch.save(value, out / fname)
        info['random'][str(seed)] = dict(generator_seeds=[52000 + seed, 53000 + seed], Q_sha256=sha(out / f'random_left_q8_s{seed}.pt'),
                                         R_sha256=sha(out / f'random_right_r4_s{seed}.pt'),
                                         subspace_overlap_with_public_gradient=dict(Q=overlap(q, lq), R=overlap(r, lr)))
    u, s, vh = torch.linalg.svd(e0, full_matrices=False)
    q = orient(u[:, :8]).float().contiguous(); r = orient(vh[:4].T).float().contiguous()
    for fname, value in (('weight_svd_left_q8.pt', q), ('weight_svd_right_r4.pt', r)):
        check_orthonormal(value, fname); torch.save(value, out / fname)
    info['weight_svd'] = dict(top_singular_values=s[:8].tolist(), Q_sha256=sha(out / 'weight_svd_left_q8.pt'),
                              R_sha256=sha(out / 'weight_svd_right_r4.pt'),
                              subspace_overlap_with_public_gradient=dict(Q=overlap(q, lq), R=overlap(r, lr)))
    dump(out / 'metadata.json', dict(status='complete', phase=23, unit=unit, model_name=cell['model_name'],
         rule='R32: QR of N(0,1), torch.Generator seeds 52000+seed / 53000+seed; W32: oriented top-8/top-4 singular vectors of E0',
         private_or_selection_or_confirmation_access=False, embedding_shape=[v, h], **info))
    del net; torch.cuda.empty_cache()
    return info


def scale_for(unit, method, seed, records):
    cell = CELLS[unit]; task, name = cell['task'], cell['model_name']
    net = M.load(name, 13); net.eval()
    row = make_job(unit, method, 'public', 'V1', 13, scale=1.) if seed == 13 else \
        dict(make_job(unit, method, 'formal', 'V1', seed, scale=1.), stage='public')
    eng = build(net, row, M.loss_fn(task, name))
    norms = [float(eng.carrier.raw_gradient(r)[eng.mask].double().norm()) for r in records]
    q90 = float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear'))
    if not q90 > 0:
        raise RuntimeError('Invalid q90')
    del eng, net; torch.cuda.empty_cache()
    return dict(q90_tail_norm=q90, scale=.1 * TASKS[task]['C'] / q90, public_record_tail_gradient_norms=norms)


def scales(unit, info):
    cell = CELLS[unit]; out = ROOT / cell['scale_receipt']
    if out.exists():
        raise RuntimeError('Scale receipt exists; refusing overwrite')
    records = M.data(cell['task'], cell['model_name'], 'public_basis'); res = {}
    res['H32'] = scale_for(unit, 'H32', 13, records)
    rel = abs(res['H32']['scale'] - cell['H32_scale']) / cell['H32_scale']
    if rel > 1e-4:
        raise RuntimeError(f'H32 scale differs from reference (rel {rel})')
    res['R32'] = {str(s): scale_for(unit, 'R32', s, records) for s in FORMAL_SEEDS}
    res['W32'] = scale_for(unit, 'W32', 13, records)
    receipt = dict(status='complete', phase=23, unit=unit, task=cell['task'], model_name=cell['model_name'], C=TASKS[cell['task']]['C'],
                   rule='0.1*C/q90 of per-record vocabulary-group gradient norm (implicit A-gradient), linear quantile, 64 public_basis, A=0, eval',
                   H32_reference_scale=cell['H32_scale'], H32_recomputed_scale=res['H32']['scale'], H32_relative_difference=rel,
                   training_scales=dict(R32={s: v['scale'] for s, v in res['R32'].items()}, W32=res['W32']['scale']),
                   methods=res, geometry=info, private_or_selection_or_confirmation_access=False,
                   basis_sha256=sha(ROOT / M.relative_data(cell['task'], cell['model_name'], 'public_basis')))
    dump(out, receipt)
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--unit', choices=('C', 'D'), required=True); a = p.parse_args()
    setup_torch(); torch.cuda.set_device(0); t = time.monotonic()
    torch.cuda.set_per_process_memory_fraction(min(1., 24 * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
    info = direction_controls(a.unit); rc = scales(a.unit, info)
    print('GEOMETRY_SCALE_COMPLETE', a.unit, 'H32 rel', rc['H32_relative_difference'], 'training', rc['training_scales'],
          'W32 overlap', info['weight_svd']['subspace_overlap_with_public_gradient'], 'sec %.0f' % (time.monotonic() - t), flush=True)
