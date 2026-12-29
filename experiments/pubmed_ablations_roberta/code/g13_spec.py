"""G13 fixed protocol (2026-11-28, Claude; notes/G13_消融实验_清单与设计_20261128.md §2-3). PubMed / RoBERTa-base, fixed rank-1 core.
  python g13_spec.py make   -> configs/jobs_g13.json, records/authorization_g13.json
Every row of every possible selection outcome is listed in advance; the queue starts only the rows of the chosen candidates."""
import json, sys, time
from settings import ROOT, read_json

SEEDS = (13, 42, 2026, 7, 1234)
TAIL_BASE = .00158113883
V = {'Vlow': .25, 'V0': .5, 'V1': 1., 'V2': 2., 'V3': 4., 'Vhigh': 8., 'Vlow2': .125}   # Vlow2: G13b            # x TAIL_BASE (phase-17/22 vocabulary grid)
W = {'Wlow2': 1e-6, 'Wlow': 3e-6, 'W0': 1e-5, 'W1': 3e-5, 'W2': 1e-4, 'W3': 3e-4, 'W4': 1e-3, 'Whigh': 3e-3}   # Ew embedding learning rates
K = {'Klow2': .0000625, 'Klow': .000125, 'K0': .00025, 'K1': .0005, 'K2': .001, 'K3': .002, 'Khigh': .004}   # core; K1 = historical C2
GRIDS = {'V': (['V0', 'V1', 'V2', 'V3'], {'V0': 'Vlow', 'V3': 'Vhigh'}), 'W': (['W0', 'W1', 'W2', 'W3', 'W4'], {'W0': 'Wlow', 'W4': 'Whigh'}),
         'K': (['K0', 'K1', 'K2', 'K3'], {'K0': 'Klow', 'K3': 'Khigh'})}
TABLE = {'V': ['Vlow', 'V0', 'V1', 'V2', 'V3', 'Vhigh'], 'W': ['Wlow', 'W0', 'W1', 'W2', 'W3', 'W4', 'Whigh'], 'K': ['Klow', 'K0', 'K1', 'K2', 'K3', 'Khigh']}
RULE = 'final_public_select_document_mean_loss_ascending_unrounded_then_token_accuracy_descending_then_table_order'
EPS = {3: (5.692702765576543, 2.989971441128281, 'records/source_accounting_PM.json'),
       1: (15.021154046058655, .9999999983146121, 'records/accounting_PM_eps1.json'),
       8: (2.5442207491604103, 7.9995065629738535, 'records/accounting_PM_eps8.json'),
       'inf': (0., None, None)}
LOCKED = 'data/geometry/roberta-base'; P22G = 'data/geometry_phase22/PM/roberta-base'; G13G = 'data/geometry_g13'
P22S = read_json(ROOT / 'records/scale_phase22_E.json')['training_scales']


def variant(name):
    """arm, route, k, r, geometry, scale key, fixed vocabulary candidate (None = selected in G13), its lock, grid."""
    pub = dict(geometry_dir=LOCKED, q_file='public_left_q8.pt', r_file='public_right_r4.pt')
    if name == 'F':
        return dict(arm='F', route='S', k=8, r=4, **pub, scale=None, fixed=None, lock=None, grid=None, direction=None)
    if name == 'H32':
        return dict(arm='H', route='S', k=8, r=4, **pub, scale=P22S['H32'], fixed='V2', lock='records/selection_phase17_B_S.json', grid='V', direction='public_gradient')
    if name == 'Ew':
        return dict(arm='Ew', route='S', k=None, r=None, **pub, scale='Ew', fixed=None, lock=None, grid='W', direction='full_dimension')
    if name == 'R32':
        return dict(arm='H', route='S', k=8, r=4, geometry_dir=P22G, q_file='random_left_q8_s{seed}.pt', r_file='random_right_r4_s{seed}.pt',
                    scale='R32', fixed='V3', lock='records/selection_phase22_E_R32.json', grid='V', direction='random_orthonormal')
    if name == 'W32':
        return dict(arm='H', route='S', k=8, r=4, geometry_dir=P22G, q_file='weight_svd_left_q8.pt', r_file='weight_svd_right_r4.pt',
                    scale=P22S['W32'], fixed='V1', lock='records/selection_phase22_E_W32.json', grid='V', direction='weight_svd_E0')
    if name in ('O', 'D'):   # phase-17 scales and selections (V1 for both)
        return dict(arm='H', route=name, k=8, r=4, **pub, scale={'O': .021021109270022945, 'D': .020963608863515903}[name], fixed='V1',
                    lock=f'records/selection_phase17_B_{name}.json', grid='V', direction='public_gradient')
    if name == 'I':
        return dict(arm='H', route='I', k=8, r=4, **pub, scale='I', fixed=None, lock=None, grid='V', direction='public_gradient')
    if name.startswith('K') and name[1:].isdigit():   # coefficient count k x r from the nested Q64 / R32 basis
        k, r = {4: (2, 2), 8: (4, 2), 128: (16, 8), 512: (32, 16), 2048: (64, 32)}[int(name[1:])]
        return dict(arm='H', route='S', k=k, r=r, geometry_dir=f'{G13G}/size', q_file='public_left_q64.pt', r_file='public_right_r32.pt',
                    scale=name, fixed=None, lock=None, grid='V', direction='public_gradient')
    if name in ('n8', 'n16', 'n256', 'WT'):
        return dict(arm='H', route='S', k=8, r=4, geometry_dir=f'{G13G}/{name}', q_file='public_left_q8.pt', r_file='public_right_r4.pt',
                    scale=name, fixed=None, lock=None, grid='V', direction='public_gradient_' + name)
    raise ValueError(name)


SELECTED = ['Ew', 'I', 'K4', 'K8', 'K128', 'K512', 'K2048', 'n8', 'n16', 'n256', 'WT']
FIXED = ['F', 'H32', 'R32', 'W32', 'O', 'D']


def rid(name, stage, eps, core, cand, seed):
    return f'G13_{name}_{stage}_e{eps}_{core}_{cand}_R{seed}'


def row(name, stage, eps, core, cand, seed, scales):
    v = variant(name); sigma, eps_up, acc = EPS[eps]
    sc = v['scale'] if not isinstance(v['scale'], str) else (P22S['R32'][str(seed if stage == 'formal' else 13)] if v['scale'] == 'R32' else scales[v['scale']]['scale'])
    tail_lr = None if v['arm'] == 'F' else (W[cand] if v['grid'] == 'W' else TAIL_BASE * V[cand])
    locks = []
    if eps == 'inf':
        locks.append(['records/selection_g13_inf_core.json', 'core_candidate'])
    if v['arm'] != 'F' and stage == 'formal':
        locks.append([f'records/selection_g13_inf_{name}.json', 'candidate'] if eps == 'inf' else
                     ([v['lock'], 'candidate'] if v['fixed'] else [f'records/selection_g13_{name}.json', 'candidate']))
    if eps == 'inf' and stage == 'public' and name == 'F':
        locks = []                                     # the core search itself
    s = seed if stage == 'formal' else 13
    return dict(phase='G13', run_id=rid(name, stage, eps, core, cand, seed), unit='G13', task='PM', model_name='roberta-base', method=name,
                arm=v['arm'], route=v['route'], k=v['k'], r=v['r'], stage=stage, candidate=cand, core_candidate=core, seed=seed, steps=256, N=1024,
                q=.25, divisor=256, C=.5, delta=1e-5, sigma=sigma, epsilon_upper=eps_up, epsilon_target=eps, nonprivate=eps == 'inf',
                accounting_receipt_path=acc, learning_rate=K[core], tail_learning_rate=tail_lr, schedule=None, tail_scale=sc,
                geometry_dir=v['geometry_dir'], q_file=v['q_file'].format(seed=s), r_file=v['r_file'].format(seed=s), direction=v['direction'],
                train_split='public_train' if stage == 'public' else 'private_train', evaluation_split='public_select' if stage == 'public' else 'confirmation',
                evaluation_size=256 if stage == 'public' else 1024, auxiliary_split=None, locks=locks, from_original_pretrained=True)


def scale_rows():
    """One public row per variant whose scale G13 computes (A = 0, scale 1 in g13_geometry.tail_q90)."""
    unit = {x: dict(scale=1.) for x in SELECTED}
    out = {n: dict(row(n, 'public', 3, 'K1', TABLE[variant(n)['grid']][2], 13, unit), tail_scale=1.) for n in SELECTED}
    out['H32_check'] = dict(row('K128', 'public', 3, 'K1', 'V1', 13, unit), k=8, r=4, tail_scale=1.)   # first 8 x 4 of the new Q64 / R32 = locked H32
    return out


def make():
    scales = read_json(ROOT / 'records/g13_scales.json'); jobs = []
    for n in SELECTED:                                                 # public selections at eps 3, core K1
        g = variant(n)['grid']; jobs += [row(n, 'public', 3, 'K1', c, 13, scales) for c in TABLE[g]]
    jobs += [row('F', 'public', 'inf', c, 'none', 13, scales) for c in TABLE['K']]           # non-private core search
    for core in TABLE['K']:
        jobs += [row('H32', 'public', 'inf', core, c, 13, scales) for c in TABLE['V']] + [row('Ew', 'public', 'inf', core, c, 13, scales) for c in TABLE['W']]
    for s in SEEDS:
        for eps in (1, 3, 8):
            jobs += [row('F', 'formal', eps, 'K1', 'none', s, scales), row('H32', 'formal', eps, 'K1', 'V2', s, scales)]
            jobs += [row('Ew', 'formal', eps, 'K1', c, s, scales) for c in TABLE['W']]
        jobs += [row(n, 'formal', 3, 'K1', variant(n)['fixed'], s, scales) for n in ('R32', 'W32', 'O', 'D')]
        jobs += [row(n, 'formal', 3, 'K1', c, s, scales) for n in SELECTED if n != 'Ew' for c in TABLE['V']]
        for core in TABLE['K']:
            jobs += [row('F', 'formal', 'inf', core, 'none', s, scales)] + [row('H32', 'formal', 'inf', core, c, s, scales) for c in TABLE['V']] + \
                    [row('Ew', 'formal', 'inf', core, c, s, scales) for c in TABLE['W']]
    jobs += [row(n, 'public', 3, 'K1', variant(n)['fixed'], 13, scales) for n in ('H32', 'R32', 'W32', 'O', 'D')] + [row('F', 'public', 3, 'K1', 'none', 13, scales)]   # smoke / reference only
    ids = [j['run_id'] for j in jobs]; assert len(ids) == len(set(ids))
    (ROOT / 'configs/jobs_g13.json').open('x').write(json.dumps(dict(jobs=jobs), indent=0))
    (ROOT / 'records/authorization_g13.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statements=[
        '2026-11-28 00:1x 用户："同意自动续跑 好了直接开跑 并告诉我明早几点可以看结果"（G13 消融：公开选参后按判据自动接正式运行；本周末 4 张卡）',
        'PubMed 1,024 篇私有训练文档与 1,024 篇确认集的使用同既往固定核心各阶段（阶段十七 / 二十二）；eps = inf 一档为非隐私参照，不作任何隐私声明'],
        run_ids=ids, gpus=[0, 1, 2, 3]), indent=1, ensure_ascii=False))
    print(len(jobs), 'jobs')


if __name__ == '__main__':
    dict(make=make)[sys.argv[1]]()
