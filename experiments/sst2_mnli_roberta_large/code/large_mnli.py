"""Claude 2026-11-20: RoBERTa-large on the full MNLI training set, eps 3, DP-GRAPE / DP-LoRA originals and + H32 plugins (G9 doc section 22).
Learning rates = the large SST-2 public-data choices (user 2026-11-20 "统一沿用large SST-2"): DP-LoRA 1e-3, DP-GRAPE 6e-4; plugin vocabulary
rates DP-LoRA 6.3e-4, DP-GRAPE 6.3e-3. Protocol of the base MNLI runs (q = 1024 / 64,005, 1,125 steps, delta = 1 / (2N), C = 10).
  python large_mnli.py make <stage>"""
import json, sys, time
from settings import ROOT, read_json
from full_spec import TASKS

SEEDS = (13, 42, 2026, 7, 1234)
AUTH = ['2026-11-20 用户："同意 统一沿用large SST-2 好了之后直接开跑"（卡 0、1 不限时，卡 2 到 12:00，卡 3 到约 03:00）', '完整 MNLI 训练集作为私有数据、matched 开发集评测已于 2026-11-16 批准（G9）']
STAGES = {'lm_e3': [('L-F', s, 1e-3, None) for s in SEEDS] + [('G-Ew', s, 6e-4, None) for s in SEEDS] + [('L-H32', s, 1e-3, 6.3e-4) for s in SEEDS] + [('G-H32', s, 6e-4, 6.3e-3) for s in SEEDS],
          'lm_e8a': [('L-F', s, 1e-3, None, 8) for s in (13, 42)],
          'lm_e8b': [('L-F', s, 1e-3, None, 8) for s in (2026, 7)],   # 2026-11-23 day (G9 doc section 23)
          'lm_e8d': [('G-Ew', s, 6e-4, None, 8) for s in (13, 42)] + [('L-F', 1234, 1e-3, None, 8)],   # 2026-11-24 day
          'lm_e8e': [('G-Ew', s, 6e-4, None, 8) for s in (2026, 7, 1234)],   # 2026-11-24 night onward
          'lm_e1a': [('G-Ew', 13, 6e-4, None, 1)],   # 2026-11-25 day
          'lm_e1b': [('L-F', s, 1e-3, None, 1) for s in (13, 42)],   # 2026-11-26 early morning
          'lm_e1c': [('G-Ew', s, 6e-4, None, 1) for s in (42, 2026, 7, 1234)] + [('L-F', s, 1e-3, None, 1) for s in (2026, 7, 1234)]}   # 2026-11-26 day + night
AUTH_E1C = ['2026-11-26 用户："目前暂时没有人跟我说要用卡4张卡我们都能用 我们来集中力量和时间跑一些最难的" "同意 这个安排很好 准备好了就开始"（large MNLI ε=1：DP-GRAPE 种子 42、2026、7、1234 于卡 0—3；之后 DP-LoRA 种子 2026、7、1234 于卡 0—2）', '完整 MNLI 训练集作为私有数据、matched 开发集评测已于 2026-11-16 批准（G9）']
AUTH_E1B = ['2026-11-26 用户："用两张卡 卡0 卡1 到9AM 各跑一个DP-LoRA ε = 1 好了就直接开始吧"（large MNLI ε=1 DP-LoRA 种子 13、42）', '完整 MNLI 训练集作为私有数据、matched 开发集评测已于 2026-11-16 批准（G9）']
AUTH_E1A = ['2026-11-25 用户："我争取到了卡2和卡3 可以用近10小时 也就是到今天傍晚7点" "可以 好了就开跑吧"（large MNLI ε=1 DP-GRAPE 种子 13，卡 2）', '完整 MNLI 训练集作为私有数据、matched 开发集评测已于 2026-11-16 批准（G9）']
AUTH_E8E = ['2026-11-24 晚 用户："先把DP-GRAPE 剩下的三个种子跑完如何? 我们今晚有只有两张卡 先各跑一个也行 请你好了就直接开始"（large MNLI ε=8 DP-GRAPE 种子 2026、7、1234；今晚卡 0、1 各一个）', '完整 MNLI 训练集作为私有数据、matched 开发集评测已于 2026-11-16 批准（G9）']
AUTH_E8D = ['2026-11-24 用户："今天白天我申请到4张卡 卡0123皆可用 可以用到今晚7PM" "同意 好了就开始吧"（large MNLI ε=8 DP-GRAPE 种子 13、42，DP-LoRA 种子 1234）', '完整 MNLI 训练集作为私有数据、matched 开发集评测已于 2026-11-16 批准（G9）']
AUTH_E8B = ['2026-11-23 晚 用户："今晚我争取来了3张卡 卡0卡1卡2 ……优先补这些空格"（large MNLI ε=8 DP-LoRA 种子 2026、7）', '完整 MNLI 训练集作为私有数据、matched 开发集评测已于 2026-11-16 批准（G9）']
AUTH_E8 = ['2026-11-23 用户："现在准备并直接开始跑吧"（large MNLI ε=8 DP-LoRA 种子 13、42，卡 0、3）', '完整 MNLI 训练集作为私有数据、matched 开发集评测已于 2026-11-16 批准（G9）']


def row(method, seed, lr, tlr, eps=3, authorization=None):
    acc = read_json(ROOT / f'records/accounting_MNLI_E18_eps{eps}.json'); t = TASKS[('MNLI', 'roberta-large')]
    return dict(run_id=f'LMNLI_{method.replace("-", "_")}_eps{eps}_lr{lr:g}' + (f'_tlr{tlr:g}' if tlr else '') + f'_R{seed}', method=method, seed=seed, unit=t['unit'],
                task='MNLI', model_name='roberta-large', N=acc['N'], q=acc['q'], divisor=acc['divisor'], steps=acc['logical_updates'], C=t['C'], sigma=acc['sigma'],
                delta=acc['delta'], learning_rate=lr, tail_learning_rate=tlr, tail_scale=t['scale'], geometry_dir=t['geometry'], schedule='constant', candidate='fixed',
                core_candidate='fixed', tail_candidate='fixed', batch_token_budget=2600, batch_cap=32, public_evaluation_steps=[],
                accounting=f'records/accounting_MNLI_E18_eps{eps}.json', authorization=authorization, epsilon_target=eps)


def make(stage):
    out = ROOT / 'configs' / stage; out.mkdir(parents=True, exist_ok=False); jobs = []
    for spec in STAGES[stage]:
        r = row(*spec, authorization=f'records/authorization_{stage}.json'); (out / f'{r["run_id"]}.json').write_text(json.dumps(r, indent=1)); jobs.append(r['run_id'])
    (ROOT / f'configs/{stage}_jobs.json').write_text(json.dumps(jobs, indent=1))
    (ROOT / f'records/authorization_{stage}.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statement=AUTH_E1C if stage == 'lm_e1c' else AUTH_E1B if stage == 'lm_e1b' else AUTH_E1A if stage == 'lm_e1a' else AUTH_E8E if stage == 'lm_e8e' else AUTH_E8D if stage == 'lm_e8d' else AUTH_E8 if stage == 'lm_e8a' else AUTH_E8B if stage == 'lm_e8b' else AUTH, run_ids=jobs, gpus=[0, 1, 2, 3] if stage == 'lm_e1c' else [0, 1] if stage == 'lm_e1b' else [2] if stage == 'lm_e1a' else [0, 1] if stage == 'lm_e8e' else [0, 1, 2] if stage == 'lm_e8d' else [0, 3] if stage == 'lm_e8a' else [0, 1] if stage in ('lm_e8b', 'lm_e3') else [0, 1]), indent=1, ensure_ascii=False))
    print(len(jobs), 'jobs')


if __name__ == '__main__':
    make(sys.argv[2])
