"""G13d (2026-12-02, Claude; notes/G13_消融实验_清单与设计_20261128.md §14): seeds 11 / 23 / 101 / 314 / 777 for the clipping variants
Cjoint, C05, C30 (the remaining 5-seed rows of item G). Rows come from g13b_spec.row, the same function as the first five seeds.
  python g13d_spec.py make     -> configs/jobs_g13d.json, records/authorization_g13d.json"""
import json, sys, time
from settings import ROOT, read_json
from g13b_spec import row, SEEDS2

NAMES = ('Cjoint', 'C05', 'C30')


def make():
    s13 = read_json(ROOT / 'records/g13_scales.json'); sb = read_json(ROOT / 'records/g13b_scales.json')
    jobs = [row(n, 'formal', 3, 'K1', 'V2', s, s13, sb) for n in NAMES for s in SEEDS2]
    ids = [j['run_id'] for j in jobs]; assert len(ids) == len(set(ids))
    old = {j['run_id'] for f in ('jobs_g13.json', 'jobs_g13b.json', 'jobs_g13c.json') for j in read_json(ROOT / 'configs' / f)['jobs']}
    assert not set(ids) & old
    (ROOT / 'configs/jobs_g13d.json').open('x').write(json.dumps(dict(jobs=jobs), indent=0))
    (ROOT / 'records/authorization_g13d.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statements=[
        '2026-12-02 02:1x 用户："然后第二件事 你说消融6种子不够 4张卡空 现在可以补 好了直接启动"'],
        run_ids=ids, gpus=[0, 1, 2, 3]), indent=1, ensure_ascii=False)); print(len(jobs), 'jobs')


if __name__ == '__main__':
    dict(make=make)[sys.argv[1]]()
