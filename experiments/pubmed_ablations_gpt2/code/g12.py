"""G12 (2026-11-27, Claude): GPT-2-small PubMed continuation, rank-1 core C1, frozen F / full-dimension Ew / H32 (notes/G12_*.md).
  python g12.py scale     -> records/ew_scale_PMC.json  (0.05 / q90 of the raw embedding-gradient norm over public_basis, pretrained, eval)
  python g12.py make      -> configs/jobs_g12.json and records/authorization_g12.json
  python g12.py choose    -> records/selection_g12_R1-H32.json, records/selection_g12_R1-Ew.json; prints CHOSEN <method> <candidate>
"""
import json, sys, time
import torch
from settings import ROOT, read_json, dump
from phase18_spec import RULE, EW_RATES, S2_FACTORS

SEEDS = (13, 42, 2026, 7, 1234)
H32_GRID = ('Vlow3', 'Vlow2', 'Vlow', 'V0'); EW_GRID = ('W0', 'W1', 'W2', 'W3')
H32_SCALE = .00392256621913767   # phase-18 PMC H32 public scale (jobs_phase18.json)
TEMPLATE = 'P18_PMC_R1-H32_formal_C2_Vlow_R13'
USER = ['2026-11-27 用户："今天白天 从现在起 我们有4卡 x12小时可用 你觉得跑什么好" "我等下要去上课了 回来要到晚上了 所以我想趁白天没人用卡尽可能利用GPU资源"；'
        '问答选择"开跑，选完自动接正式"与"A + B"（B = 本组：GPT-2 PubMed 冻结 / 原维 / H32，公开选参后按判据自动接正式 5 个种子）',
        'PubMed 1,024 篇私有训练文档与确认集的使用同阶段十八（2026-10-25 批准）']


def rid(method, stage, tail, seed):
    return f'G12_PMC_{method}_{stage}_C1_{tail}_R{seed}'


def row(method, stage, tail, seed, ew_scale):
    base = [r for r in read_json(ROOT / 'configs/jobs_phase18_template.json')['jobs'] if r['run_id'] == TEMPLATE][0]
    r = dict(base, phase='G12', run_id=rid(method, stage, tail, seed), method=method, stage=stage, core_candidate='C1', tail_candidate=tail,
             candidate=tail if method != 'R1-F' else 'C1', seed=seed, search_stage=None if stage == 'formal' else 'G12',
             train_split='public_train' if stage == 'public' else 'private_train', evaluation_split='public_select' if stage == 'public' else 'confirmation',
             evaluation_size=256 if stage == 'public' else 1024, tail_scale={'R1-F': None, 'R1-H32': H32_SCALE, 'R1-Ew': ew_scale}[method])
    locks = [['records/selection_phase18_B_R1-F.json', 'core_candidate']]
    if stage == 'formal' and method != 'R1-F':
        locks.append([f'records/selection_g12_{method}.json', 'tail_candidate'])
    r['required_locks'] = locks if stage == 'formal' else []
    return r


def scale():
    from phase18_tasks import data, loss_fn
    from phase18_model import load, GPT2Carrier
    torch.set_num_threads(2); out = ROOT / 'records/ew_scale_PMC.json'; assert not out.exists()
    net = load(13); net.eval(); c = GPT2Carrier(net, 13, 'Ew', tail_scale=1., loss_fn=loss_fn('PMC'))
    basis = data('PMC', 'public_basis'); assert len(basis) == 64; norms = []
    for rec in basis:
        v = c.raw_gradient(rec); norms.append(float(v[c.tail_mask].double().norm()))
    q = float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9))
    dump(out, dict(task='PMC', rule='0.05 / q90 of the per-record raw embedding-gradient norm over public_basis (64), pretrained GPT-2, eval mode', q90=q, scale=.05 / q, records=64))
    print('EW_SCALE', q, .05 / q, flush=True)


def make():
    sc = read_json(ROOT / 'records/ew_scale_PMC.json')['scale']; jobs = []
    jobs += [row('R1-H32', 'public', t, 13, sc) for t in H32_GRID] + [row('R1-Ew', 'public', t, 13, sc) for t in EW_GRID]
    jobs += [row('R1-F', 'formal', 'none', s, sc) for s in SEEDS]
    jobs += [row('R1-H32', 'formal', t, s, sc) for t in H32_GRID for s in SEEDS] + [row('R1-Ew', 'formal', t, s, sc) for t in EW_GRID for s in SEEDS]
    (ROOT / 'configs/jobs_g12.json').open('x').write(json.dumps(dict(jobs=jobs), indent=1))
    (ROOT / 'records/authorization_g12.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statements=USER,
        scope='8 public selection runs; formal: R1-F 5 seeds, R1-H32 and R1-Ew 5 seeds each at the chosen candidate only; GPUs 0-3',
        run_ids=[j['run_id'] for j in jobs]), indent=1, ensure_ascii=False))
    print(len(jobs), 'jobs')


def choose():
    """Phase-18 rule: final public_select loss ascending (unrounded), then token accuracy descending, then grid order. Public data only."""
    for method, grid in (('R1-H32', H32_GRID), ('R1-Ew', EW_GRID)):
        rows = []
        for t in grid:
            m = read_json(ROOT / 'results/public' / rid(method, 'public', t, 13) / 'metrics.json')
            rows.append(dict(candidate=t, loss=m['final_evaluation']['all']['document_mean_loss'], accuracy=m['final_evaluation']['all']['token_accuracy']))
        best = min(rows, key=lambda r: (r['loss'], -r['accuracy'], grid.index(r['candidate'])))['candidate']
        dump(ROOT / f'records/selection_g12_{method}.json', dict(method=method, rule=RULE, grid=list(grid), candidates=rows, selected=best,
             edge=best in (grid[0], grid[-1]), selection_did_not_access_confirmation=True, created_unix=time.time()))
        print('CHOSEN', method, best, flush=True)


if __name__ == '__main__':
    dict(scale=scale, make=make, choose=choose)[sys.argv[1]]()
