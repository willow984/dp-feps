"""G13c (2026-11-29 day, Claude; G13 doc §12): (1) RoBERTa-large noise sweep F / Ew / H32 x eps 1, 3, 8, inf (fixed rank-1 core, phase-22 H32
configuration: core 5e-4, vocabulary V1, scale 0.014948); (2) coefficient counts 1, 8192, 32768 on RoBERTa-base (nested Q256 / R128);
(3) seeds 11 / 23 / 101 / 314 / 777 for the clipping variants Cs1 and C20.
  python g13c_spec.py geometry   -> data/geometry_g13/size2/ and records/g13c_scales.json
  python g13c_spec.py make       -> configs/jobs_g13c.json, records/authorization_g13c.json"""
import json, sys, time
import torch
from settings import ROOT, read_json, dump
from g13_spec import row as row13, rid, TABLE, SEEDS
from g13b_spec import SEEDS2, CLIPS, row as row13b

ALL = SEEDS + SEEDS2; G2 = 'data/geometry_g13/size2'
SIZES = {'K1': (1, 1), 'K8192': (128, 64), 'K32768': (256, 128)}
LARGE = dict(model_name='roberta-large', geometry_dir='data/geometry/roberta-large', q_file='public_left_q8.pt', r_file='public_right_r4.pt')
H32L = .014947770659489795


def q90(row):
    import phase22_models as M
    from g13_engine import build
    name = row['model_name']; net = M.load(name, 13); net.eval(); eng = build(net, dict(row, tail_scale=1.), M.loss_fn('PM', name))
    norms = [float(eng.carrier.raw_gradient(r)[eng.mask].double().norm()) for r in M.data('PM', name, 'public_basis')]
    del eng, net; torch.cuda.empty_cache()
    return float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear'))


def geometry():
    import phase22_models as M
    from g13_geometry import mean_gradient, svd_basis, angle
    out = ROOT / G2; out.mkdir(parents=True, exist_ok=False)
    q, r, top = svd_basis(mean_gradient(M.data('PM', 'roberta-base', 'public_basis')), 256, 128)
    torch.save(q, out / 'public_left_q256.pt'); torch.save(r, out / 'public_right_r128.pt')
    q8 = torch.load(ROOT / 'data/geometry/roberta-base/public_left_q8.pt', weights_only=True); r4 = torch.load(ROOT / 'data/geometry/roberta-base/public_right_r4.pt', weights_only=True)
    info = dict(angle_Q8=angle(q[:, :8], q8), angle_R4=angle(r[:, :4], r4)); assert max(info.values()) < 1.; print('NESTED', info, flush=True)
    res = dict(nested=info)
    for n in SIZES:
        q = q90(size_row(n, 'public', 'V1', 13, 1.)); res[n] = dict(q90=q, scale=.05 / q); print('SCALE', n, res[n], flush=True)
    q = q90(large_row('Ew', 'public', 3, 'K1', 'W2', 13, 1.)); res['L_Ew'] = dict(q90=q, scale=.05 / q); print('SCALE L_Ew', res['L_Ew'], flush=True)
    q = q90(large_row('H32', 'public', 3, 'K1', 'V1', 13, H32L)); res['L_H32_check'] = dict(q90=q, scale=.05 / q, locked=H32L); print('SCALE L_H32 check', res['L_H32_check'], flush=True)
    dump(ROOT / 'records/g13c_scales.json', res)


def size_row(n, stage, cand, seed, scale):
    k, r = SIZES[n]; base = row13('K128', stage, 3, 'K1', cand, seed, {'K128': dict(scale=1.)})
    return dict(base, run_id=rid(n, stage, 3, 'K1', cand, seed), method=n, k=k, r=r, geometry_dir=G2, q_file='public_left_q256.pt',
                r_file='public_right_r128.pt', tail_scale=scale, locks=[[f'records/selection_g13c_{n}.json', 'candidate']] if stage == 'formal' else [])


def large_row(name, stage, eps, core, cand, seed, scale):
    base = row13(name, stage, eps, core, cand, seed, {'Ew': dict(scale=1.)})
    locks = []
    if eps == 'inf' and not (stage == 'public' and name == 'F'):
        locks.append(['records/selection_g13c_L_inf_core.json', 'core_candidate'])
    if stage == 'formal' and name != 'F':
        locks.append([f'records/selection_g13c_L_inf_{name}.json', 'candidate'] if eps == 'inf' else
                     (['records/selection_g13c_L_Ew.json', 'candidate'] if name == 'Ew' else ['records/selection_phase22_C_H32_historical.json', 'candidate']))
    return dict(base, **LARGE, run_id='G13L' + rid(name, stage, eps, core, cand, seed)[3:], tail_scale=None if name == 'F' else scale, locks=locks)


def make():
    sc = read_json(ROOT / 'records/g13c_scales.json'); jobs = []
    sL = lambda n: H32L if n == 'H32' else sc['L_Ew']['scale']
    for n in SIZES:
        jobs += [size_row(n, 'public', c, 13, sc[n]['scale']) for c in TABLE['V']] + [size_row(n, 'formal', c, s, sc[n]['scale']) for c in TABLE['V'] for s in ALL]
    jobs += [row13b(n, 'formal', 3, 'K1', 'V2', s, read_json(ROOT / 'records/g13_scales.json'), read_json(ROOT / 'records/g13b_scales.json')) for n in ('Cs1', 'C20') for s in SEEDS2]
    jobs += [large_row('Ew', 'public', 3, 'K1', c, 13, sL('Ew')) for c in TABLE['W']]
    for s in SEEDS:
        for e in (1, 3, 8):
            jobs += [large_row('F', 'formal', e, 'K1', 'none', s, None), large_row('H32', 'formal', e, 'K1', 'V1', s, H32L)] + [large_row('Ew', 'formal', e, 'K1', c, s, sL('Ew')) for c in TABLE['W']]
    jobs += [large_row('F', 'public', 'inf', c, 'none', 13, None) for c in TABLE['K']]
    for core in TABLE['K']:
        jobs += [large_row('H32', 'public', 'inf', core, c, 13, H32L) for c in TABLE['V']] + [large_row('Ew', 'public', 'inf', core, c, 13, sL('Ew')) for c in TABLE['W']]
        for s in SEEDS:
            jobs += [large_row('F', 'formal', 'inf', core, 'none', s, None)] + [large_row('H32', 'formal', 'inf', core, c, s, H32L) for c in TABLE['V']] + \
                    [large_row('Ew', 'formal', 'inf', core, c, s, sL('Ew')) for c in TABLE['W']]
    ids = [j['run_id'] for j in jobs]; assert len(ids) == len(set(ids))
    (ROOT / 'configs/jobs_g13c.json').open('x').write(json.dumps(dict(jobs=jobs), indent=0))
    (ROOT / 'records/authorization_g13c.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statements=[
        '2026-11-29 11:3x 用户："可以 好了直接开跑"（今天白天 4 卡：RoBERTa-large 噪声扫描、系数个数两端、裁剪变体补种子、显存微基准；选参后自动续跑）'],
        run_ids=ids, gpus=[0, 1, 2, 3]), indent=1, ensure_ascii=False)); print(len(jobs), 'jobs')


if __name__ == '__main__':
    dict(geometry=geometry, make=make)[sys.argv[1]]()
