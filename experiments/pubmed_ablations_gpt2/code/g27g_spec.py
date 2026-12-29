"""G27 GPT-2 (2026-12-18, Claude; notes/G27_消融补全_Figure5-6_Table3-4_20261218.md): Figure-5 variants on the G12 protocol (rank-1 core C1,
PubMed, eps 3): coefficient counts K1..K32768 from one nested public SVD basis, random directions R32, embedding-weight SVD W32.
  python g27g_spec.py geometry  -> data/geometry_g27/{size,R32,W32}/ (public data and the pretrained model only)
  python g27g_spec.py scales    -> records/g27g_scales.json (0.05 / q90 of ||Q^T G_i R|| over public_basis, phase-18 rule)
  python g27g_spec.py make      -> configs/jobs_g27g.json, records/authorization_g27g.json"""
import json, sys, time
import torch
from settings import ROOT, read_json, dump
from phase18_tasks import data, loss_fn
from phase18_model import load
from g12 import row as row12, SEEDS

OUT = ROOT / 'data/geometry_g27'
SIZES = {'K1': (1, 1), 'K4': (2, 2), 'K8': (4, 2), 'K128': (16, 8), 'K512': (32, 16), 'K2048': (64, 32), 'K8192': (128, 64), 'K32768': (256, 128)}
VARIANTS = list(SIZES) + ['R32', 'W32']
SMALL, LARGE = ['Vlow3', 'Vlow2', 'Vlow'], ['Vlow4', 'Vlow3', 'Vlow2']
CANDS = {n: (LARGE if n in ('K512', 'K2048', 'K8192', 'K32768') else SMALL) for n in VARIANTS}
EXT = {n: ({'Vlow4': 'Vlow5', 'Vlow2': 'Vlow'} if CANDS[n] == LARGE else {'Vlow3': 'Vlow4', 'Vlow': 'V0'}) for n in VARIANTS}
EVERY = ['Vlow5', 'Vlow4', 'Vlow3', 'Vlow2', 'Vlow', 'V0']
RSEEDS = sorted(set(SEEDS) | {13})


def orient(x):
    positions = x.abs().argmax(dim=0)
    return x * x[positions, torch.arange(x.shape[1])].sign()


def orthonormal_check(x):
    err = float((x.double().T @ x.double() - torch.eye(x.shape[1], dtype=torch.float64)).abs().max()); assert err < 1e-5, err


def geometry():
    """phase18_geometry.run (SVD of the unweighted mean tied-vocabulary gradient over public_basis) with 256 / 128 columns;
    random orthonormal Q8 / R4 per seed; left / right singular vectors of the pretrained embedding matrix."""
    OUT.mkdir(parents=True, exist_ok=False); info = {}
    records = data('PMC', 'public_basis'); assert len(records) == 64
    net = load(13); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    weight = net.transformer.wte.weight; weight.requires_grad_(True); lf = loss_fn('PMC')
    acc = torch.zeros(tuple(weight.shape), dtype=torch.float64)
    for r in records:
        g, = torch.autograd.grad(lf(net, r), (weight,)); assert torch.isfinite(g).all(); acc.add_(g.detach().double().cpu())
    acc.div_(64); gram = acc.T @ acc
    eig, vectors = torch.linalg.eigh(gram); idx = torch.argsort(eig, descending=True)[:256]; top = eig[idx]; assert float(top[-1]) > 0
    right = orient(vectors[:, idx]); q = (acc @ right / top.sqrt()[None, :]).float().contiguous(); rr = right[:, :128].float().contiguous()
    orthonormal_check(q); orthonormal_check(rr); (OUT / 'size').mkdir()
    torch.save(q, OUT / 'size/public_left_q256.pt'); torch.save(rr, OUT / 'size/public_right_r128.pt')
    q8, r4 = (torch.load(ROOT / 'data/geometry/PMC' / f, weights_only=True).double() for f in ('public_left_q8.pt', 'public_right_r4.pt'))
    cos = lambda a, b: float(((a.double() * b).sum(0).abs() / (a.double().norm(dim=0) * b.norm(dim=0))).min())
    info['size'] = dict(k=256, r=128, eigenvalues_top8=top[:8].tolist(), min_cos_Q8=cos(q[:, :8], q8), min_cos_R4=cos(rr[:, :4], r4))
    print('SIZE', info['size']['min_cos_Q8'], info['size']['min_cos_R4'], flush=True)
    assert min(info['size']['min_cos_Q8'], info['size']['min_cos_R4']) > .9998   # nested: first 8 / 4 = the G12 H32 directions
    E = weight.detach().double().cpu(); del net; torch.cuda.empty_cache()
    U, S, Vh = torch.linalg.svd(E, full_matrices=False); (OUT / 'W32').mkdir()
    wq, wr = orient(U[:, :8]).float().contiguous(), orient(Vh[:4].T).float().contiguous(); orthonormal_check(wq); orthonormal_check(wr)
    torch.save(wq, OUT / 'W32/weight_svd_left_q8.pt'); torch.save(wr, OUT / 'W32/weight_svd_right_r4.pt')
    info['W32'] = dict(singular_values_top8=S[:8].tolist()); (OUT / 'R32').mkdir()
    for s in RSEEDS:
        g = torch.Generator().manual_seed(900000 + s)
        lq, _ = torch.linalg.qr(torch.randn(E.shape[0], 8, generator=g, dtype=torch.float64)); rq, _ = torch.linalg.qr(torch.randn(E.shape[1], 4, generator=g, dtype=torch.float64))
        torch.save(lq.float().contiguous(), OUT / f'R32/random_left_q8_s{s}.pt'); torch.save(rq.float().contiguous(), OUT / f'R32/random_right_r4_s{s}.pt')
    info['R32'] = dict(seeds=RSEEDS, rule='QR of a Gaussian matrix, generator seed 900000 + run seed')
    dump(OUT / 'metadata.json', dict(status='complete', model='gpt2', task='PMC', accessed_split='public_basis',
                                     private_or_selection_or_confirmation_access=False, **info))


def files(name, seed):
    if name in SIZES:
        k, r = SIZES[name]
        return dict(k=k, r=r, geometry_dir='data/geometry_g27/size', q_file='public_left_q256.pt', r_file='public_right_r128.pt')
    if name == 'W32':
        return dict(k=8, r=4, geometry_dir='data/geometry_g27/W32', q_file='weight_svd_left_q8.pt', r_file='weight_svd_right_r4.pt')
    return dict(k=8, r=4, geometry_dir='data/geometry_g27/R32', q_file=f'random_left_q8_s{seed}.pt', r_file=f'random_right_r4_s{seed}.pt')


def scales():
    out = ROOT / 'records/g27g_scales.json'; assert not out.exists()
    records = data('PMC', 'public_basis'); net = load(13); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    weight = net.transformer.wte.weight; weight.requires_grad_(True); lf = loss_fn('PMC'); dev = weight.device
    bases = {('size', 0): files('K1', 13)} | {('W32', 0): files('W32', 13)} | {('R32', s): files('R32', s) for s in RSEEDS}
    qr = {key: (torch.load(ROOT / f['geometry_dir'] / f['q_file'], weights_only=True).to(dev),
                torch.load(ROOT / f['geometry_dir'] / f['r_file'], weights_only=True).to(dev)) for key, f in bases.items()}
    norms = {n: [] for n in SIZES} | {'W32': []} | {f'R32_s{s}': [] for s in RSEEDS}
    for rec in records:
        g, = torch.autograd.grad(lf(net, rec), (weight,))
        q, r = qr[('size', 0)]; full = q.T @ g @ r
        for n, (k, rr) in SIZES.items():
            norms[n].append(float(full[:k, :rr].double().norm()))
        q, r = qr[('W32', 0)]; norms['W32'].append(float((q.T @ g @ r).double().norm()))
        for s in RSEEDS:
            q, r = qr[('R32', s)]; norms[f'R32_s{s}'].append(float((q.T @ g @ r).double().norm()))
    res = {}
    for n, v in norms.items():
        q90 = float(torch.quantile(torch.tensor(v, dtype=torch.float64), .9, interpolation='linear')); res[n] = dict(q90=q90, scale=.05 / q90)
        print('SCALE', n, q90, .05 / q90, flush=True)
    dump(out, res)


def rid(name, stage, tail, seed):
    return f'G27G_PMC_{name}_{stage}_C1_{tail}_R{seed}'


def row(name, stage, tail, seed, sc):
    base = row12('R1-H32', stage, tail, seed, None)
    key = f'R32_s{seed if stage == "formal" else 13}' if name == 'R32' else name
    r = dict(base, phase='G27G', unit='G27G', run_id=rid(name, stage, tail, seed), variant=name, **files(name, seed if stage == 'formal' else 13),
             tail_scale=sc[key]['scale'], geometry_metadata_sha256=None)
    locks = [['records/selection_phase18_B_R1-F.json', 'core_candidate']]
    if stage == 'formal':
        locks.append([f'records/selection_g27g_{name}.json', 'tail_candidate'])
    r['required_locks'] = locks if stage == 'formal' else []
    return r


def make():
    sc = read_json(ROOT / 'records/g27g_scales.json'); jobs = []
    for n in VARIANTS:
        jobs += [row(n, 'public', t, 13, sc) for t in EVERY] + [row(n, 'formal', t, s, sc) for t in EVERY for s in SEEDS]
    ids = [j['run_id'] for j in jobs]; assert len(ids) == len(set(ids))
    (ROOT / 'configs/jobs_g27g.json').open('x').write(json.dumps(dict(jobs=jobs), indent=1))
    (ROOT / 'records/authorization_g27g.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statements=[
        '2026-12-18 08:0x 用户："我同意你上述说的所有 今天不让GPT工作 我们的额度充足 你现在来列任务清单"；09:0x "你需要做什么请继续"'
        '（G27：GPT-2 Figure 5 补全，公开选参后按判据自动接正式 5 个种子）',
        'PubMed 1,024 篇私有训练文档与确认集的使用同 G12 / 阶段十八'], run_ids=ids), indent=1, ensure_ascii=False))
    print(len(jobs), 'jobs')


if __name__ == '__main__':
    dict(geometry=geometry, scales=scales, make=make)[sys.argv[1]]()
