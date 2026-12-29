"""G13b (2026-11-28 night, Claude; notes/G13_消融实验_清单与设计_20261128.md §11): seeds 11 / 23 / 101 / 314 / 777 for every G13 cell
(10 seeds per cell), one more grid point at the four unresolved boundaries, and the clipping variants (item G).
  python g13b_spec.py r32      -> data/geometry_g13/R32/ (phase-22 rule for the new seeds) and records/g13b_scales.json
  python g13b_spec.py make     -> configs/jobs_g13b.json, records/authorization_g13b.json"""
import json, sys, time
import torch
from settings import ROOT, read_json, dump, sha
from g13_spec import row as row13, rid, SEEDS, variant, P22S, G13G

SEEDS2 = (11, 23, 101, 314, 777); ALL = SEEDS + SEEDS2
FIXED_E3 = {'R32': 'V3', 'W32': 'V1', 'O': 'V1', 'D': 'V1', 'I': 'V2', 'n8': 'V1', 'n16': 'V2', 'n256': 'V2', 'WT': 'V2',
            'K4': 'V1', 'K8': 'V0', 'K128': 'V1', 'K512': 'V1'}            # G13 public selections (records/selection_g13_*.json, phase 17 / 22)
CLIPS = {'C05': dict(mode='split', tail_fraction=.05), 'C20': dict(mode='split', tail_fraction=.2), 'C30': dict(mode='split', tail_fraction=.3),
         'Cs1': dict(mode='split', tail_fraction=.1), 'Cjoint': dict(mode='joint')}
V_ALL = ['Vlow2', 'Vlow', 'V0', 'V1', 'V2', 'V3', 'Vhigh']; W_ALL = ['Wlow2', 'Wlow', 'W0', 'W1', 'W2', 'W3', 'W4', 'Whigh']


def r32():
    import phase22_models as M
    from phase22_geometry import check_orthonormal
    from g13_geometry import tail_q90
    out = ROOT / f'{G13G}/R32'; out.mkdir(parents=True, exist_ok=False)
    net = M.load('roberta-base', 13); v, h = M.word_weight('roberta-base', net).shape; del net; torch.cuda.empty_cache(); res = {}
    for seed in SEEDS2:
        gq = torch.Generator().manual_seed(52000 + seed); gr = torch.Generator().manual_seed(53000 + seed)
        q = torch.linalg.qr(torch.randn(v, 8, generator=gq, dtype=torch.float64))[0].float().contiguous()
        r = torch.linalg.qr(torch.randn(h, 4, generator=gr, dtype=torch.float64))[0].float().contiguous()
        for fname, value in ((f'random_left_q8_s{seed}.pt', q), (f'random_right_r4_s{seed}.pt', r)):
            check_orthonormal(value, fname); torch.save(value, out / fname)
        base = dict(row13('R32', 'public', 3, 'K1', 'V3', 13, {}), geometry_dir=f'{G13G}/R32', q_file=f'random_left_q8_s{seed}.pt', r_file=f'random_right_r4_s{seed}.pt')
        q90 = tail_q90(base); res[f'R32_{seed}'] = dict(q90=q90, scale=.1 * .5 / q90, generator_seeds=[52000 + seed, 53000 + seed]); print('SCALE R32', seed, res[f'R32_{seed}'], flush=True)
    dump(ROOT / 'records/g13b_scales.json', res)


def row(name, stage, eps, core, cand, seed, scales13, scales_b):
    if name in CLIPS:
        r = row13('H32', stage, eps, core, cand, seed, scales13)
        return dict(r, run_id=rid(name, stage, eps, core, cand, seed), method=name, clip=CLIPS[name], tail_scale=1. if name == 'Cs1' else r['tail_scale'])
    r = row13(name, stage, eps, core, cand, seed, scales13) if not (name == 'R32' and seed in SEEDS2) else \
        dict(row13('R32', stage, eps, core, cand, 13, scales13), run_id=rid('R32', stage, eps, core, cand, seed), seed=seed, geometry_dir=f'{G13G}/R32',
             q_file=f'random_left_q8_s{seed}.pt', r_file=f'random_right_r4_s{seed}.pt', tail_scale=scales_b[f'R32_{seed}']['scale'])
    if eps == 'inf' or name == 'K2048':      # the boundary groups lock to the G13b selection records
        locks = [[x[0].replace('selection_g13_', 'selection_g13b_'), x[1]] for x in r['locks']]
        if name == 'K2048' and stage == 'formal':
            locks = [['records/selection_g13b_K2048.json', 'candidate']]
        r = dict(r, locks=locks)
    return r


def make():
    s13 = read_json(ROOT / 'records/g13_scales.json'); sb = read_json(ROOT / 'records/g13b_scales.json'); old = {j['run_id'] for j in read_json(ROOT / 'configs/jobs_g13.json')['jobs']}
    jobs = []
    for s in SEEDS2:
        for eps in (1, 3, 8):
            jobs += [row('F', 'formal', eps, 'K1', 'none', s, s13, sb), row('H32', 'formal', eps, 'K1', 'V2', s, s13, sb), row('Ew', 'formal', eps, 'K1', 'W2', s, s13, sb)]
        jobs += [row(n, 'formal', 3, 'K1', c, s, s13, sb) for n, c in FIXED_E3.items()]
    jobs += [row(n, 'formal', 3, 'K1', 'V2', s, s13, sb) for n in CLIPS for s in SEEDS]
    jobs += [row('K2048', 'public', 3, 'K1', 'Vlow2', 13, s13, sb)] + [row('K2048', 'formal', 3, 'K1', c, s, s13, sb) for c in ('Vlow', 'Vlow2') for s in ALL]
    jobs += [row('F', 'public', 'inf', 'Klow2', 'none', 13, s13, sb), row('Ew', 'public', 'inf', 'Klow', 'Wlow2', 13, s13, sb)]
    jobs += [row('H32', 'public', 'inf', 'Klow2', c, 13, s13, sb) for c in V_ALL] + [row('Ew', 'public', 'inf', 'Klow2', c, 13, s13, sb) for c in W_ALL]
    for core in ('Klow', 'Klow2'):
        for s in ALL:
            jobs += [row('F', 'formal', 'inf', core, 'none', s, s13, sb)] + [row('H32', 'formal', 'inf', core, c, s, s13, sb) for c in V_ALL] + \
                    [row('Ew', 'formal', 'inf', core, c, s, s13, sb) for c in W_ALL]
    seen, uniq = set(old), []
    for j in jobs:   # rows already in jobs_g13.json keep their original definition (and are not run twice)
        if j['run_id'] not in seen:
            seen.add(j['run_id']); uniq.append(j)
    (ROOT / 'configs/jobs_g13b.json').open('x').write(json.dumps(dict(jobs=uniq), indent=0))
    (ROOT / 'records/authorization_g13b.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statements=[
        '2026-11-28 23:0x 用户："今晚我们有4GPU使用 不限时间 并且这一周我很累了 我想早睡 请你直接排实验吧 今晚4卡 到明早7点我起来看结果"',
        '周末自动续跑已于 2026-11-28 00:1x 批准（"同意自动续跑 好了直接开跑"）；PubMed 数据使用同 G13；eps = inf 为非隐私参照'],
        run_ids=[j['run_id'] for j in uniq], gpus=[0, 1, 2, 3]), indent=1, ensure_ascii=False))
    print(len(uniq), 'new rows')


if __name__ == '__main__':
    dict(r32=r32, make=make)[sys.argv[1]]()
