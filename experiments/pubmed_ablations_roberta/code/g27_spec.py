"""G27 (2026-12-18, Claude; notes/G27_消融补全_Figure5-6_Table3-4_20261218.md): RoBERTa-large ablation completion on the G13 engine
(fixed rank-1 core, G13L configuration: core K1 = 5e-4, PubMed, eps 3). Variants: coefficient counts K1..K32768 (Figure 5a), WikiText
directions WT (Figure 5b), ends I / O / D (Table 4), public-sample counts n8 / n16 / n256 (Figure 6).
  python g27_spec.py geometry  -> data/geometry_g27/{size,n8,n16,n256,WT}/ (public data and the pretrained model only)
  python g27_spec.py scales    -> records/g27_scales.json (scale = 0.1 C / q90 of the raw tail norm on public_basis, as G13)
  python g27_spec.py make      -> configs/jobs_g27.json, records/authorization_g27.json"""
import json, sys, time
import torch
from settings import ROOT, read_json, dump
from g13_spec import row as row13, TABLE, SEEDS, TAIL_BASE, V
import phase22_models as M

NAME = 'roberta-large'
OUT = ROOT / 'data/geometry_g27'
LOCKED = ROOT / 'data/geometry/roberta-large'
WT_BASIS = '/home/ly/projects/DP-GRAPE/dpgrape_g7_claude_20261112/engine/data/WT/roberta-base/public_basis.json'   # same tokenizer as RoBERTa-large
SIZES = {'K1': (1, 1), 'K4': (2, 2), 'K8': (4, 2), 'K128': (16, 8), 'K512': (32, 16), 'K2048': (64, 32), 'K8192': (128, 64), 'K32768': (256, 128)}
ROUTES = ('I', 'O', 'D')
SUBSETS = ('n8', 'n16', 'n256')
FIG5 = list(SIZES) + ['WT']
ALLV = FIG5 + list(ROUTES) + list(SUBSETS)
CANDS = {n: (['Vlow', 'V0', 'V1'] if n in ('K512', 'K2048', 'K8192', 'K32768') else ['V0', 'V1', 'V2']) for n in ALLV}
EXT = {n: ({'Vlow': 'Vlow2', 'V1': 'V2'} if CANDS[n][0] == 'Vlow' else {'V0': 'Vlow', 'V2': 'V3'}) for n in ALLV}
EVERY = ['Vlow2', 'Vlow', 'V0', 'V1', 'V2', 'V3', 'Vhigh']


def mean_gradient(records):
    """Same rule as g13_geometry.mean_gradient, for RoBERTa-large."""
    net = M.load(NAME, 13); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    w = M.word_weight(NAME, net); w.requires_grad_(True); lf = M.loss_fn('PM', NAME)
    acc = torch.zeros(tuple(w.shape), dtype=torch.float64)
    for r in records:
        g, = torch.autograd.grad(lf(net, r), (w,)); assert torch.isfinite(g).all(); acc.add_(g.detach().double().cpu())
    del net; torch.cuda.empty_cache()
    return acc / len(records)


def geometry():
    from g13_geometry import svd_basis, angle, sha_ids
    OUT.mkdir(parents=True, exist_ok=False); info = {}
    q8, r4 = (torch.load(LOCKED / f, weights_only=True) for f in ('public_left_q8.pt', 'public_right_r4.pt'))
    basis = M.data('PM', NAME, 'public_basis'); assert len(basis) == 64
    q, rr, top = svd_basis(mean_gradient(basis), 256, 128); (OUT / 'size').mkdir()
    torch.save(q, OUT / 'size/public_left_q256.pt'); torch.save(rr, OUT / 'size/public_right_r128.pt')
    info['size'] = dict(records='public_basis 64', k=256, r=128, eigenvalues_top16=top[:16].tolist(),
                        angle_Q8_vs_locked=angle(q[:, :8], q8), angle_R4_vs_locked=angle(rr[:, :4], r4))
    print('SIZE', info['size']['angle_Q8_vs_locked'], info['size']['angle_R4_vs_locked'], flush=True)
    assert max(info['size']['angle_Q8_vs_locked'], info['size']['angle_R4_vs_locked']) < 1.   # nested: first 8 / 4 = locked H32 subspace
    train = M.data('PM', NAME, 'public_train')
    wt = json.loads(open(WT_BASIS).read()); assert len(wt) == 64
    for name, recs, src in (('n8', basis[:8], 'public_basis first 8'), ('n16', basis[:16], 'public_basis first 16'),
                            ('n256', train[:256], 'public_train first 256'), ('WT', wt, 'WikiText public_basis 64 (G7)')):
        q, rr, top = svd_basis(mean_gradient(recs), 8, 4); (OUT / name).mkdir()
        torch.save(q, OUT / name / 'public_left_q8.pt'); torch.save(rr, OUT / name / 'public_right_r4.pt')
        info[name] = dict(records=src, ids_sha=sha_ids(recs), angle_Q_vs_locked=angle(q, q8), angle_R_vs_locked=angle(rr, r4))
        print(name, info[name]['angle_Q_vs_locked'], info[name]['angle_R_vs_locked'], flush=True)
    dump(OUT / 'metadata.json', dict(status='complete', model_name=NAME, private_or_selection_or_confirmation_access=False, **info))


def geo(name):
    if name in SIZES:
        k, r = SIZES[name]
        return dict(k=k, r=r, geometry_dir='data/geometry_g27/size', q_file='public_left_q256.pt', r_file='public_right_r128.pt')
    if name in ROUTES:
        return dict(k=8, r=4, geometry_dir='data/geometry/roberta-large', q_file='public_left_q8.pt', r_file='public_right_r4.pt')
    return dict(k=8, r=4, geometry_dir=f'data/geometry_g27/{name}', q_file='public_left_q8.pt', r_file='public_right_r4.pt')


def rid(name, stage, cand, seed):
    return f'G27L_{name}_{stage}_e3_K1_{cand}_R{seed}'


def row(name, stage, cand, seed, scale):
    template = name if name in ROUTES or name in SUBSETS or name == 'WT' else 'K128'
    base = row13(template, stage, 3, 'K1', cand, seed, {template: dict(scale=1.)})
    return dict(base, phase='G27', unit='G27', model_name=NAME, method=name, run_id=rid(name, stage, cand, seed), **geo(name),
                tail_learning_rate=TAIL_BASE * V[cand], tail_scale=scale,
                direction='public_gradient_WikiText' if name == 'WT' else base['direction'],
                locks=[[f'records/selection_g27_{name}.json', 'candidate']] if stage == 'formal' else [])


def scales():
    from g13c_spec import q90
    out = ROOT / 'records/g27_scales.json'; assert not out.exists(); res = {}
    for n in ALLV:
        q = q90(row(n, 'public', 'V1', 13, 1.)); res[n] = dict(q90=q, scale=.05 / q); print('SCALE', n, q, res[n]['scale'], flush=True)
    dump(out, res)


def make():
    sc = read_json(ROOT / 'records/g27_scales.json'); jobs = []
    for n in ALLV:
        s = sc[n]['scale']
        jobs += [row(n, 'public', c, 13, s) for c in EVERY] + [row(n, 'formal', c, seed, s) for c in EVERY for seed in SEEDS]
    ids = [j['run_id'] for j in jobs]; assert len(ids) == len(set(ids))
    (ROOT / 'configs/jobs_g27.json').open('x').write(json.dumps(dict(jobs=jobs), indent=0))
    (ROOT / 'records/authorization_g27.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statements=[
        '2026-12-18 08:0x 用户："我同意你上述说的所有 今天不让GPT工作 我们的额度充足 你现在来列任务清单"；"按照T0-T8顺序 哪些可以你现在写好代码和脚本 挂在后台运行"'
        '（G27：RoBERTa-large 消融补全，公开选参后按判据自动接正式运行；今天 4 张卡）',
        'PubMed 1,024 篇私有训练文档与 1,024 篇确认集的使用同 G13L'], run_ids=ids, gpus=[0, 1, 2, 3]), indent=1, ensure_ascii=False))
    print(len(jobs), 'jobs')


if __name__ == '__main__':
    dict(geometry=geometry, scales=scales, make=make)[sys.argv[1]]()
