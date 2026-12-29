"""G13 public geometry and public scales (2026-11-28, Claude). Public data and the pretrained model only.
  python g13_geometry.py directions   -> data/geometry_g13/{size,n8,n16,n256,WT}/...
  python g13_geometry.py scales       -> records/g13_scales.json  (scale = 0.1 C / q90 of the per-record raw tail norm, public_basis 64, eval mode)
Rule for the directions = phase22_geometry.public_geometry (SVD of the mean shared-vocabulary gradient), with more columns or other public records."""
import json, math, shutil, sys
import torch
from settings import ROOT, dump, sha
import phase22_models as M
from phase22_geometry import orient, check_orthonormal

OUT = ROOT / 'data/geometry_g13'
LOCKED = ROOT / 'data/geometry/roberta-base'
WT = '/home/ly/projects/DP-GRAPE/dpgrape_g7_claude_20261112/engine/data/geometry/WT/roberta-base'


def mean_gradient(records):
    net = M.load('roberta-base', 13); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    w = M.word_weight('roberta-base', net); w.requires_grad_(True); lf = M.loss_fn('PM', 'roberta-base')
    acc = torch.zeros(tuple(w.shape), dtype=torch.float64)
    for r in records:
        g, = torch.autograd.grad(lf(net, r), (w,)); assert torch.isfinite(g).all(); acc.add_(g.detach().double().cpu())
    del net; torch.cuda.empty_cache()
    return acc / len(records)


def svd_basis(acc, k, r):
    gram = acc.T @ acc; eig, vec = torch.linalg.eigh(gram); idx = torch.argsort(eig, descending=True)[:k]; top = eig[idx]
    assert float(top[-1]) > 0
    right = orient(vec[:, idx]); q = (acc @ right / top.sqrt()[None, :]).float().contiguous(); rr = right[:, :r].float().contiguous()
    check_orthonormal(q, 'Q'); check_orthonormal(rr, 'R')
    return q, rr, top


def angle(new, old):
    new, old = new.double(), old.double(); cos = (new * old).sum(0) / (new.norm(dim=0) * old.norm(dim=0))
    return max(math.degrees(math.acos(min(1., abs(float(c))))) for c in cos)


def directions():
    OUT.mkdir(parents=True, exist_ok=False); info = {}
    q8, r4 = (torch.load(LOCKED / f, weights_only=True) for f in ('public_left_q8.pt', 'public_right_r4.pt'))
    basis = M.data('PM', 'roberta-base', 'public_basis'); assert len(basis) == 64
    q, rr, top = svd_basis(mean_gradient(basis), 64, 32); (OUT / 'size').mkdir()
    torch.save(q, OUT / 'size/public_left_q64.pt'); torch.save(rr, OUT / 'size/public_right_r32.pt')
    info['size'] = dict(records='public_basis 64', k=64, r=32, eigenvalues_top64=top.tolist(), angle_Q8_vs_locked=angle(q[:, :8], q8), angle_R4_vs_locked=angle(rr[:, :4], r4))
    assert max(info['size']['angle_Q8_vs_locked'], info['size']['angle_R4_vs_locked']) < 1.   # nested: the first 8 / 4 columns are the locked H32 subspace
    train = M.data('PM', 'roberta-base', 'public_train')
    for name, recs in (('n8', basis[:8]), ('n16', basis[:16]), ('n256', train[:256])):
        q, rr, top = svd_basis(mean_gradient(recs), 8, 4); (OUT / name).mkdir()
        torch.save(q, OUT / name / 'public_left_q8.pt'); torch.save(rr, OUT / name / 'public_right_r4.pt')
        info[name] = dict(records=f'{"public_train" if name == "n256" else "public_basis"} first {len(recs)}', ids_sha=sha_ids(recs),
                          angle_Q_vs_locked=angle(q, q8), angle_R_vs_locked=angle(rr, r4))
    (OUT / 'WT').mkdir()
    for f in ('public_left_q8.pt', 'public_right_r4.pt', 'metadata.json'):
        shutil.copy(f'{WT}/{f}', OUT / 'WT' / f)
    info['WT'] = dict(source=WT, Q_sha256=sha(OUT / 'WT/public_left_q8.pt'), R_sha256=sha(OUT / 'WT/public_right_r4.pt'),
                      angle_Q_vs_locked=angle(torch.load(OUT / 'WT/public_left_q8.pt', weights_only=True), q8),
                      angle_R_vs_locked=angle(torch.load(OUT / 'WT/public_right_r4.pt', weights_only=True), r4))
    dump(OUT / 'metadata.json', dict(status='complete', private_or_selection_or_confirmation_access=False, **info))
    print(json.dumps({k: {a: b for a, b in v.items() if 'angle' in a} for k, v in info.items()}))


def sha_ids(recs):
    import hashlib
    return hashlib.sha256('\n'.join(str(r['id']) for r in recs).encode()).hexdigest()


def tail_q90(row):
    from g13_engine import build
    net = M.load('roberta-base', 13); net.eval(); eng = build(net, dict(row, tail_scale=1.), M.loss_fn('PM', 'roberta-base'))
    norms = [float(eng.carrier.raw_gradient(r)[eng.mask].double().norm()) for r in M.data('PM', 'roberta-base', 'public_basis')]
    del eng, net; torch.cuda.empty_cache()
    return float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear'))


def scales():
    from g13_spec import scale_rows
    out = ROOT / 'records/g13_scales.json'; assert not out.exists(); res = {}
    for key, row in scale_rows().items():
        q = tail_q90(row); res[key] = dict(q90=q, scale=.1 * row['C'] / q); print('SCALE', key, q, res[key]['scale'], flush=True)
    dump(out, res)


if __name__ == '__main__':
    dict(directions=directions, scales=scales)[sys.argv[1]]()
