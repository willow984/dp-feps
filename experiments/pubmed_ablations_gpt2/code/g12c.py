"""G12c (2026-11-28 night, Claude; G13 doc §11): GPT-2 eps = 1 with seeds 11 / 23 / 101 / 314 / 777, and one more point (1e-6) below the
unresolved eps = inf Ew choice (Wm1). Same rules as G12b.  python g12c.py make | queue"""
import json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from settings import ROOT, read_json, dump
import g12b

SEEDS2 = (11, 23, 101, 314, 777); LOG = ROOT / 'logs/g12c.log'


def make():
    jobs = [dict(g12b.row(m, 'formal', 1, 'C1', t, 13), seed=s, run_id=g12b.rid(m, 'formal', 1, 'C1', t, s)) for s in SEEDS2
            for m, t in (('R1-F', 'none'), ('R1-H32', 'Vlow2'), ('R1-Ew', 'W1'))]
    jobs += [g12b.row('R1-Ew', 'public', 'inf', 'C1', 'Wm2', 13)]
    jobs += [dict(g12b.row('R1-Ew', 'formal', 'inf', 'C1', 'Wm2', s), required_locks=[['records/selection_g12b_inf_core.json', 'core_candidate'],
             ['records/selection_g12c_inf_R1-Ew.json', 'tail_candidate']]) for s in g12b.SEEDS]
    (ROOT / 'configs/jobs_g12c.json').open('x').write(json.dumps(dict(jobs=jobs), indent=0))
    (ROOT / 'records/authorization_g12c.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statements=[
        '2026-11-28 23:0x 用户："今晚我们有4GPU使用 不限时间 ……请你直接排实验吧 今晚4卡 到明早7点我起来看结果"', '周末自动续跑已批准（11-28 00:1x）'],
        run_ids=[j['run_id'] for j in jobs]), indent=1, ensure_ascii=False)); print(len(jobs), 'jobs')


def queue():
    def log(t):
        with LOG.open('a') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + t + '\n')
    todo = [g12b.rid('R1-Ew', 'public', 'inf', 'C1', 'Wm2', 13)] + [g12b.rid(m, 'formal', 1, 'C1', t, s) for s in SEEDS2 for m, t in (('R1-H32', 'Vlow2'), ('R1-F', 'none'), ('R1-Ew', 'W1'))]
    running, decided = {}, False; log('QUEUE START')
    while todo or running or not decided:
        for run, (p, gpu) in list(running.items()):
            if p.poll() is not None:
                log(f'END {run} gpu {gpu} exit {p.returncode}'); del running[run]
        pub = g12b.rid('R1-Ew', 'public', 'inf', 'C1', 'Wm2', 13)
        if not decided and pub not in running and pub not in todo:
            if g12b.result(pub) is None:
                decided = True; log('GROUP inf_R1-Ew FAILED')
            else:
                rows = [dict(candidate=c, loss=g12b.result(g12b.rid('R1-Ew', 'public', 'inf', 'C1', c, 13))['document_mean_loss'],
                             accuracy=g12b.result(g12b.rid('R1-Ew', 'public', 'inf', 'C1', c, 13))['token_accuracy']) for c in ('Wm2', 'Wm1', 'W0', 'W1', 'W2', 'W3')]
                best = min(rows, key=lambda r: (r['loss'], -r['accuracy'], ['Wm2', 'Wm1', 'W0', 'W1', 'W2', 'W3'].index(r['candidate'])))['candidate']
                dump(ROOT / 'records/selection_g12c_inf_R1-Ew.json', dict(group='inf_R1-Ew', candidates=rows, selected=best, boundary_unresolved=best == 'Wm2',
                     selection_did_not_access_confirmation=True, created_unix=time.time()))
                log(f'CHOSEN inf_R1-Ew {best} ' + json.dumps({r["candidate"]: round(r["loss"], 6) for r in rows})); decided = True
                if best == 'Wm2':
                    todo += [g12b.rid('R1-Ew', 'formal', 'inf', 'C1', 'Wm2', s) for s in g12b.SEEDS]
        while todo and len(running) < 4:
            run = todo.pop(0); gpu = min(range(4), key=lambda x: sum(1 for _, (_, y) in running.items() if y == x))
            p = subprocess.Popen(['bash', '-c', f'source {g12b.ENV}; cd {ROOT}/code; CUDA_VISIBLE_DEVICES={gpu} exec {g12b.PY} train_phase18.py --run-id {run} > {ROOT}/logs/{run}.log 2>&1'])
            running[run] = (p, gpu); log(f'START {run} gpu {gpu} pid {p.pid}')
        time.sleep(20)
    log('QUEUE DONE')


if __name__ == '__main__':
    dict(make=make, queue=queue)[sys.argv[1]]()
