"""G12b (2026-11-28, Claude; G13 item A', notes/G13_消融实验_清单与设计_20261128.md): GPT-2 PubMed F / Ew / H32 at eps = 1, 8 (only sigma changes;
G12 selections C1 / Vlow2 / W1) and eps = inf (sigma = 0, non-private reference; core then vocabulary rates re-selected on public data).
  python g12b.py make        -> configs/jobs_g12b.json, records/authorization_g12b.json
  python g12b.py queue [n]   -> n slots per GPU 0-3"""
import json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from settings import ROOT, read_json, dump

SEEDS = (13, 42, 2026, 7, 1234)
EPS = {1: (15.021154046058655, .9999999983146121, 'records/accounting_PM_eps1.json'), 8: (2.5442207491604103, 7.9995065629738535, 'records/accounting_PM_eps8.json'),
       'inf': (0., None, None)}
CORE = (['E1', 'C2', 'C1', 'C0'], {'E1': 'E3', 'C0': 'E0'}, ['E3', 'E1', 'C2', 'C1', 'C0', 'E0'])
H32 = (['Vlow3', 'Vlow2', 'Vlow', 'V0'], {'Vlow3': 'Vlow4', 'V0': 'V1'}, ['Vlow4', 'Vlow3', 'Vlow2', 'Vlow', 'V0', 'V1'])
EW = (['W0', 'W1', 'W2', 'W3'], {'W0': 'Wm1', 'W3': 'W4'}, ['Wm1', 'W0', 'W1', 'W2', 'W3', 'W4'])
BASE = {r['run_id']: r for r in read_json(ROOT / 'configs/jobs_g12.json')['jobs']}
LOG = ROOT / 'logs/g12b.log'; PY = (ROOT / 'runtime/python.txt').read_text().strip(); ENV = ROOT / 'runtime/env_phase16.sh'


def rid(m, stage, eps, core, tail, seed):
    return f'G12_PMC_{m}_{stage}_e{eps}_{core}_{tail}_R{seed}'


def row(m, stage, eps, core, tail, seed):
    g12 = {'R1-F': 'none', 'R1-H32': 'Vlow2', 'R1-Ew': 'W1'}[m]
    base = BASE[f'G12_PMC_{m}_formal_C1_{g12}_R{seed if stage == "formal" else 13}']
    if stage == 'public':
        base = dict(base, stage='public', search_stage='G12b', train_split='public_train', evaluation_split='public_select', evaluation_size=256)
    sigma, up, acc = EPS[eps]; locks = list(base['required_locks']) if eps != 'inf' else []
    if eps == 'inf' and not (stage == 'public' and m == 'R1-F'):
        locks = [['records/selection_g12b_inf_core.json', 'core_candidate']] + ([[f'records/selection_g12b_inf_{m}.json', 'tail_candidate']] if stage == 'formal' and m != 'R1-F' else [])
    return dict(base, run_id=rid(m, stage, eps, core, tail, seed), phase='G12b', seed=seed, core_candidate=core, tail_candidate=tail,
                candidate=tail if m != 'R1-F' else core, sigma=sigma, epsilon_upper=up, accounting_receipt_path=acc, nonprivate=eps == 'inf', required_locks=locks)


def make():
    jobs = [row(m, 'formal', e, 'C1', t, s) for e in (1, 8) for s in SEEDS for m, t in (('R1-F', 'none'), ('R1-H32', 'Vlow2'), ('R1-Ew', 'W1'))]
    jobs += [row('R1-F', 'public', 'inf', c, 'none', 13) for c in CORE[2]]
    for c in CORE[2]:
        jobs += [row('R1-H32', 'public', 'inf', c, t, 13) for t in H32[2]] + [row('R1-Ew', 'public', 'inf', c, t, 13) for t in EW[2]]
        jobs += [row('R1-F', 'formal', 'inf', c, 'none', s) for s in SEEDS] + [row('R1-H32', 'formal', 'inf', c, t, s) for t in H32[2] for s in SEEDS] + \
                [row('R1-Ew', 'formal', 'inf', c, t, s) for t in EW[2] for s in SEEDS]
    ids = [j['run_id'] for j in jobs]; assert len(ids) == len(set(ids))
    (ROOT / 'configs/jobs_g12b.json').open('x').write(json.dumps(dict(jobs=jobs), indent=0))
    (ROOT / 'records/authorization_g12b.json').open('x').write(json.dumps(dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), user_statements=[
        '2026-11-28 00:1x 用户："同意自动续跑 好了直接开跑"（G13 计划 A′：GPT-2 噪声与预算扫描，选参后自动接正式）；00:3x："你继续执行 不要中断 测好了之后直接开跑"',
        'PubMed 1,024 篇私有训练文档与确认集的使用同阶段十八 / G12；eps = inf 为非隐私参照'], run_ids=ids), indent=1, ensure_ascii=False))
    print(len(jobs), 'jobs')


def log(t):
    with LOG.open('a') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + t + '\n')


def result(run):
    p = ROOT / 'results' / ('public' if '_public_' in run else 'formal') / run / 'metrics.json'
    return json.loads(p.read_text())['final_evaluation']['all'] if p.exists() else None


def queue(slots):
    pending, running, status, chosen = [], {}, {}, {}
    def add(runs, prio):
        for r in runs:
            pending.append((prio, len(status), r)); status[r] = 'pending'
    groups = {'inf_core': [CORE, lambda c: rid('R1-F', 'public', 'inf', c, 'none', 13), list(CORE[0]), None]}
    add([rid(m, 'formal', e, 'C1', t, s) for e in (1, 8) for s in SEEDS for m, t in (('R1-H32', 'Vlow2'), ('R1-F', 'none'), ('R1-Ew', 'W1'))], 1)
    add([groups['inf_core'][1](c) for c in CORE[0]], 0)
    log(f'QUEUE START slots/gpu {slots}')
    while pending or running or any(v[3] is None for v in groups.values()):
        for run, (p, gpu) in list(running.items()):
            if p.poll() is not None:
                status[run] = 'ok' if p.returncode == 0 and result(run) else 'failed'; log(f'END {run} gpu {gpu} exit {p.returncode}'); del running[run]
        for name, g in list(groups.items()):
            grid, of, cands, done = g
            if done is not None or any(status.get(of(c)) != 'ok' for c in cands):
                if done is None and any(status.get(of(c)) == 'failed' for c in cands):
                    g[3] = 'failed'; log(f'GROUP {name} FAILED')
                continue
            rows = [dict(candidate=c, loss=result(of(c))['document_mean_loss'], accuracy=result(of(c))['token_accuracy']) for c in cands]
            best = min(rows, key=lambda r: (r['loss'], -r['accuracy'], grid[2].index(r['candidate'])))['candidate']
            if best in grid[1] and len(cands) == len(grid[0]):
                cands.append(grid[1][best]); add([of(grid[1][best])], 0); log(f'GROUP {name} initial {best} at the grid end -> extension {grid[1][best]}'); continue
            g[3] = best
            dump(ROOT / f'records/selection_g12b_{name}.json', dict(group=name, rule='final public_select document_mean_loss ascending, then token accuracy, then grid order',
                 candidates=rows, selected=best, extension=cands[len(grid[0])] if len(cands) > len(grid[0]) else None, selection_did_not_access_confirmation=True, created_unix=time.time()))
            log(f'CHOSEN {name} {best} ' + json.dumps({r["candidate"]: round(r["loss"], 6) for r in rows}))
            if name == 'inf_core':
                chosen['core'] = best
                groups['inf_R1-H32'] = [H32, (lambda c, b=best: rid('R1-H32', 'public', 'inf', b, c, 13)), list(H32[0]), None]
                groups['inf_R1-Ew'] = [EW, (lambda c, b=best: rid('R1-Ew', 'public', 'inf', b, c, 13)), list(EW[0]), None]
                add([rid('R1-H32', 'public', 'inf', best, c, 13) for c in H32[0]] + [rid('R1-Ew', 'public', 'inf', best, c, 13) for c in EW[0]], 0)
                add([rid('R1-F', 'formal', 'inf', best, 'none', s) for s in SEEDS], 1)
            else:
                m = name[4:]; add([rid(m, 'formal', 'inf', chosen['core'], best, s) for s in SEEDS], 1)
        pending.sort()
        while pending and len(running) < slots * 4:
            _, _, run = pending.pop(0)
            load = {x: sum(1 for _, (_, y) in running.items() if y == x) for x in range(4)}; gpu = min(range(4), key=lambda x: load[x])
            p = subprocess.Popen(['bash', '-c', f'source {ENV}; cd {ROOT}/code; CUDA_VISIBLE_DEVICES={gpu} exec {PY} train_phase18.py --run-id {run} > {ROOT}/logs/{run}.log 2>&1'])
            running[run] = (p, gpu); status[run] = 'running'; log(f'START {run} gpu {gpu} pid {p.pid}')
        if all(v[3] is not None for v in groups.values()) and not pending and not running:
            break
        time.sleep(20)
    log('QUEUE DONE')


if __name__ == '__main__':
    queue(int(sys.argv[2])) if sys.argv[1] == 'queue' else make()
