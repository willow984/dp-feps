"""Claude 2026-11-19: RoBERTa-large on the full SST-2 training set, DP-GRAPE / DP-LoRA originals and + H32 plugins (G9 doc section 20).
  python large_sst2.py make <stage>   -> configs/<stage>/*.json + configs/<stage>_jobs.json   (stage lists in STAGES)
  python large_sst2.py analyze        -> every completed cell: GLUE dev accuracy, public_select loss
Protocol of the base runs (q = 1024 / 64,005, 188 steps, delta = 1 / (2N), C = 0.5); sigma from records/accounting_SST2_eps<e>.json
(copies of the G9 records). Unit B of phase16_spec.CELLS: RoBERTa-large SST-2 public H32 directions and scale."""
import json, math, sys
import numpy as np
from settings import ROOT, read_json
from full_spec import TASKS

SEEDS = (13, 42, 2026, 7, 1234); SEEDS2 = (11, 23, 101, 314, 777)
BUDGET, CAP = 2600, 32   # execution chunking only (memory / speed); the logical batch and divisor do not depend on it
TAILS = (6.3e-4, 2e-3, 6.3e-3); GRAPE_GRID = (7.5e-5, 1.5e-4, 3e-4, 6e-4, 1.2e-3)
AUTH_NIGHT2 = ['2026-11-20 用户："同意 统一沿用large SST-2 好了之后直接开跑"（卡 3 跑短任务到约 03:00）', '完整 SST-2 训练集作为私有数据已批准']
AUTH_DAY = ['2026-11-20 用户："同意 按你规划的开跑吧"（10 小时、4 张卡：卡 0、1、2 每卡 2 个，卡 3 每次 1 个；RoBERTa-large SST-2 各格加 5 个种子，G9 文档第 21 节）', '完整 SST-2 训练集作为私有数据、GLUE 开发集评测已于 2026-11-15/16 批准']
AUTH = ['2026-11-20 用户："同意 好了后直接开始 希望你充分利用这段时间的资源(3张GPU和时间)"；卡 0、1、2 到 10:00；RoBERTa-large SST-2 剩余部分按 G9 文档第 20.2 节的预定规则自动续跑', '完整 SST-2 训练集作为私有数据、GLUE 开发集评测已于 2026-11-15/16 批准']
STAGES = {'l_sel': [('G-Ew', s, lr, None, 3) for lr in (7.5e-5, 1.5e-4, 3e-4) for s in (13, 42)] + [('L-F', s, lr, None, 3) for lr in (2.5e-4, 5e-4, 1e-3) for s in (13, 42)],   # G9 doc section 20, stage 1
          'l_ext': [('G-Ew', s, 6e-4, None, 3) for s in (13, 42)] + [('L-F', s, 2e-3, None, 3) for s in (13, 42)],   # stage 1 edge extension
          'l_ext2': [('G-Ew', s, 1.2e-3, None, 3) for s in (13, 42)],   # night 11-20, part 1
          'l_t1L': [('L-F', s, 1e-3, None, 3) for s in (2026, 7, 1234)] + [('L-F', s, 1e-3, None, e) for e in (1, 8) for s in SEEDS],
          'l_tailL': [('L-H32', s, 1e-3, t, 3) for t in TAILS for s in (13, 42)],
          'l_s10': [(m, s, lr, t, e) for (m, lr, t, eps) in (('L-F', 1e-3, None, (1, 3, 8)), ('G-Ew', 6e-4, None, (1, 3, 8)), ('L-H32', 1e-3, 6.3e-4, (3,)), ('G-H32', 6e-4, 6.3e-3, (3,)))
                    for e in eps for s in SEEDS2],   # 2026-11-20 day: five more seeds for every large SST-2 cell (G9 doc section 21)
          'l_tailx': [('G-H32', s, 6e-4, 2e-2, 3) for s in (13, 42)] + [('L-H32', s, 1e-3, 2e-4, 3) for s in (13, 42)],   # 2026-11-20 night: tail-edge extension (G9 doc section 22)
          'smoke': [('G-Ew', 13, 3e-4, None, 3), ('G-H32', 13, 3e-4, 2e-3, 3), ('L-F', 13, 5e-4, None, 3), ('L-H32', 13, 5e-4, 6.3e-4, 3)]}


def row(method, seed, lr, tlr=None, eps=3, authorization=None):
    acc = read_json(ROOT / f'records/accounting_SST2_eps{eps}.json'); t = TASKS[('SST2', 'roberta-large')]
    return dict(run_id=f'LSST2_{method.replace("-", "_")}_eps{eps}_lr{lr:g}' + (f'_tlr{tlr:g}' if tlr else '') + f'_R{seed}', method=method, seed=seed, unit=t['unit'],
                task='SST2', model_name='roberta-large', N=acc['N'], q=acc['q'], divisor=acc['divisor'], steps=acc['logical_updates'], C=t['C'], sigma=acc['sigma'],
                delta=acc['delta'], learning_rate=lr, tail_learning_rate=tlr, tail_scale=t['scale'], geometry_dir=t['geometry'], schedule='constant', candidate='fixed',
                core_candidate='fixed', tail_candidate='fixed', batch_token_budget=BUDGET, batch_cap=CAP, public_evaluation_steps=[],
                accounting=f'records/accounting_SST2_eps{eps}.json', authorization=authorization, epsilon_target=eps)


def make(stage):
    out = ROOT / 'configs' / stage; out.mkdir(parents=True, exist_ok=False); jobs = []
    for spec in (STAGES[stage] if stage in STAGES else dynamic(stage)):
        r = row(*spec, authorization=f'records/authorization_{stage}.json'); (out / f'{r["run_id"]}.json').write_text(json.dumps(r, indent=1)); jobs.append(r['run_id'])
    (ROOT / f'configs/{stage}_jobs.json').write_text(json.dumps(jobs, indent=1)); print(len(jobs), 'jobs')
    import time
    (ROOT / f'records/authorization_{stage}.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statement=AUTH_DAY if stage == 'l_s10' else AUTH_NIGHT2 if stage == 'l_tailx' else AUTH, run_ids=jobs, gpus=[0, 1, 2, 3] if stage == 'l_s10' else [3] if stage == 'l_tailx' else [0, 1, 2]), indent=1, ensure_ascii=False))


def public_loss(method, lr, tlr, seeds=(13, 42)):
    """Mean public_select loss of the eps-3 runs of one cell; None if a run is missing or incomplete."""
    out = []
    for sd in seeds:
        d = ROOT / 'results/runs' / row(method, sd, lr, tlr)['run_id']
        if not (d / 'metadata.json').exists() or read_json(d / 'metadata.json')['status'] != 'complete':
            return None
        out.append(acc(d / 'final_public_select.jsonl')[1])
    return float(np.mean(out))


def select():
    """G9 doc section 20.2 (written before the results): lowest mean public_select loss over seeds 13, 42; ties broken by grid order.
    DP-GRAPE core: grid GRAPE_GRID, no further extension (an upper-edge choice is reported as such). Tails: grid TAILS at the chosen core."""
    path = ROOT / 'records/large_selection.json'; sel = read_json(path) if path.exists() else {}
    g = {lr: public_loss('G-Ew', lr, None) for lr in GRAPE_GRID}
    if all(v is not None for v in g.values()):
        sel['grape_lr'] = min(GRAPE_GRID, key=lambda lr: (g[lr], GRAPE_GRID.index(lr))); sel['grape_table'] = {f'{k:g}': v for k, v in g.items()}
    lt = {t: public_loss('L-H32', 1e-3, t) for t in TAILS}
    if all(v is not None for v in lt.values()):
        sel['lora_tail'] = min(TAILS, key=lambda t: (lt[t], TAILS.index(t))); sel['lora_tail_table'] = {f'{k:g}': v for k, v in lt.items()}
    if 'grape_lr' in sel:
        gt = {t: public_loss('G-H32', sel['grape_lr'], t) for t in TAILS}
        if all(v is not None for v in gt.values()):
            sel['grape_tail'] = min(TAILS, key=lambda t: (gt[t], TAILS.index(t))); sel['grape_tail_table'] = {f'{k:g}': v for k, v in gt.items()}
    path.write_text(json.dumps(sel, indent=1)); print(json.dumps(sel))


def dynamic(stage):
    sel = read_json(ROOT / 'records/large_selection.json')
    if stage == 'l_t1G':
        return [('G-Ew', s, sel['grape_lr'], None, 3) for s in (2026, 7, 1234)] + [('G-Ew', s, sel['grape_lr'], None, e) for e in (1, 8) for s in SEEDS]
    if stage == 'l_tailG':
        return [('G-H32', s, sel['grape_lr'], t, 3) for t in TAILS for s in (13, 42)]
    if stage == 'l_seedL':
        return [('L-H32', s, 1e-3, sel['lora_tail'], 3) for s in (2026, 7, 1234)]
    if stage == 'l_seedG':
        return [('G-H32', s, sel['grape_lr'], sel['grape_tail'], 3) for s in (2026, 7, 1234)]
    raise KeyError(stage)


def acc(path):
    rows = [json.loads(l) for l in open(path)]; return 100 * float(np.mean([int(np.argmax(r['label_logits'])) == r['label'] for r in rows])), float(np.mean([r['loss'] for r in rows]))


def analyze():
    cells = {}
    for d in sorted((ROOT / 'results/runs').glob('LSST2_*')):
        m = read_json(d / 'metadata.json')
        if m['status'] != 'complete':
            print('NOT COMPLETE', d.name, m['status']); continue
        c = read_json(d / 'config.json'); dev = acc(d / 'final_evaluation.jsonl'); sel = acc(d / 'final_public_select.jsonl')
        cells.setdefault((c['method'], c['epsilon_target'], c['learning_rate'], c['tail_learning_rate']), {})[c['seed']] = dict(dev=dev[0], sel_loss=sel[1])
    for k, v in sorted(cells.items(), key=lambda x: str(x[0])):
        d = [x['dev'] for x in v.values()]
        print(k, 'seeds', list(v), 'dev', [round(x, 2) for x in d], 'mean %.2f' % np.mean(d) + (' (SD %.2f)' % np.std(d, ddof=1) if len(d) > 1 else ''), '| public_select loss %.4f' % np.mean([x['sel_loss'] for x in v.values()]))


if __name__ == '__main__':
    make(sys.argv[2]) if sys.argv[1] == 'make' else select() if sys.argv[1] == 'select' else analyze()
