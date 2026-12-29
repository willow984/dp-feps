"""Claude 2026-11-27: configs + authorization for large SST-2 DP-Adam + H32 (G9 doc section 24).
  python make_configs.py <stage>"""
import json, sys, time
from full_contract import ROOT
from full_spec import config

STAGES = {'sel': [(13, lr, 6.3e-4) for lr in (1e-4, 2e-4, 4e-4)] + [(13, 2e-4, 2e-3)],
          'seeds': [(s, 2e-4, 6.3e-4) for s in (42, 2026, 7, 1234)]}   # sel: 2026-11-27 01:46 learning-rate selection, seed 13; seeds: 06:5x selected 2e-4 / 6.3e-4 (G9 doc 24.1)
AUTH = {'seeds': ['2026-11-27 用户："同意 准备好了直接开跑"（§24 计划第 2 步：选中配置补种子 42、2026、7、1234，卡 0—3）；06:45 用户："请汇报结果"', '完整 SST-2 训练集作为私有数据、GLUE 开发集评测已于 2026-11-16 批准（G9）'],
        'sel': ['2026-11-27 用户："接下来我们来补表 2 large SST-2 DP-Adam这一个 目前4卡可用" "同意 准备好了直接开跑"（选参 4 次：核心 1e-4 / 2e-4 / 4e-4 × 词表 6.3e-4，核心 2e-4 × 词表 2e-3，种子 13，卡 0—3）', '完整 SST-2 训练集作为私有数据、GLUE 开发集评测已于 2026-11-16 批准（G9）']}


def make(stage):
    out = ROOT / 'configs' / stage; out.mkdir(parents=True, exist_ok=False); jobs = []
    for seed, lr, tlr in STAGES[stage]:
        r = dict(config('A-H32', seed, lr, tlr), authorization=f'records/authorization_{stage}.json')
        (out / f'{r["run_id"]}.json').write_text(json.dumps(r, indent=1)); jobs.append(r['run_id'])
    (ROOT / f'records/authorization_{stage}.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statement=AUTH[stage], run_ids=jobs, gpus=[0, 1, 2, 3]), indent=1, ensure_ascii=False))
    print(jobs)


if __name__ == '__main__':
    make(sys.argv[1])
