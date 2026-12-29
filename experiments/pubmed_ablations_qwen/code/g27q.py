"""G27Q (2026-12-18, Claude; notes/G27_消融补全_Figure5-6_Table3-4_20261218.md): Qwen2.5-0.5B PubMed on the fixed rank-1 core of
Table 3 and Figure 5. The block is Table 1's Qwen DP-FEPS block (d p^T on the seven linears of every layer, plus the q/k/v biases) with
p fixed at its seeded N(0, 1) draw and left out of the DP vector, as in the RoBERTa (G13) and GPT-2 (G12) fixed cores. Arms:
  F  frozen embedding: one ball C over the block;
  E  full-dim tied embedding as the second group: block <= C sqrt(.99), s * embedding gradient <= 0.1 C;
  H  k x r coefficients A, E = E0 + Q A R^T at both ends, grouped like E (variants H32 = G19's Q8 / R4, K1..K32768 from one nested
     public basis, R32 random, W32 embedding-weight SVD).
Clipping, noise (sigma C on every coordinate), Adam and evaluation are g14_dp's (G19 / G25), unchanged. eps = inf: sigma = 0,
clipping kept (non-private reference).
  python g27q.py geometry              -> data/geometry_g27/{size,R32,W32}/ (public_basis and the pretrained model only)
  python g27q.py scales                -> records/g27q_scales.json (0.05 / q90 over public_basis of each arm's tail-gradient norm)
  python g27q.py config <variant> <stage> <eps> <core> <tail> <sc> <seed>   -> configs/<run_id>.json
  python g27q.py run <config> [--two-steps]"""
import json, math, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F

from g14_common import ROOT, SOURCE, PRIVACY, read_json, dump, load_model, check_run_id, result_ok, EVAL_SIZE
from g14_model import QwenDP
from g14_dp import Trainer, evaluate

OUT = ROOT / 'data/geometry_g27'
SCALES = ROOT / 'records/g27q_scales.json'
AUTH = ROOT / 'records/authorization_g27q.json'
G19_GEOMETRY = '../dpgrape_g19_qwen_claude_20261210/data/PMC/geometry'
SEEDS = (13, 42, 2026, 7, 1234)
SIZES = {'K1': (1, 1), 'K4': (2, 2), 'K8': (4, 2), 'K128': (16, 8), 'K512': (32, 16), 'K2048': (64, 32), 'K8192': (128, 64), 'K32768': (256, 128)}
FIG5 = list(SIZES) + ['R32', 'W32']
CORE = {'Cm3': 3.90625e-6, 'Cm2': 7.8125e-6, 'Cm1': 1.5625e-5, 'C0': 3.125e-5, 'C1': 6.25e-5, 'C2': 1.25e-4, 'C3': 2.5e-4}
TAIL = {('Tm%d' % -j if j < 0 else 'T%d' % j): 1.9764235375e-4 * 2. ** j for j in range(-6, 5)}   # T0 = Table 1's Qwen DP-FEPS tail rate
EW = {'Wm2': 1e-6, 'Wm1': 3e-6, 'W0': 1e-5, 'W1': 3e-5, 'W2': 1e-4, 'W3': 3e-4, 'W4': 1e-3}   # G12's GPT-2 Ew rates
MB = {'F': 8, 'H': 8, 'E': 4}   # E: microbatch 4 measured 2026-12-19 01:1x (16 s/step alone, peak 14.9 GiB; microbatch 2: 28 s/step)


def arm(variant):
    return variant if variant in ('F', 'E') else 'H'


def setup():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load(split):
    rows = read_json(SOURCE / 'data/PMC' / f'{split}.json')
    if len({r['id'] for r in rows}) != len(rows) or any(r['task'] != 'PMC' or not 1 <= len(r['input_ids']) <= 128 for r in rows):
        raise ValueError(f'PMC/{split}: invalid records')
    return rows


def files(variant, seed):
    if variant == 'H32':
        return dict(k=8, r=4, geometry_dir=G19_GEOMETRY, q_file='public_left_q8.pt', r_file='public_right_r4.pt')
    if variant in SIZES:
        k, r = SIZES[variant]
        return dict(k=k, r=r, geometry_dir='data/geometry_g27/size', q_file='public_left_q256.pt', r_file='public_right_r128.pt')
    if variant == 'W32':
        return dict(k=8, r=4, geometry_dir='data/geometry_g27/W32', q_file='weight_svd_left_q8.pt', r_file='weight_svd_right_r4.pt')
    if variant in ('n8', 'n16', 'n256'):   # Figure 6 (2026-12-19): directions from 8 / 16 public_basis or 256 public_train records
        return dict(k=8, r=4, geometry_dir=f'data/geometry_g27/{variant}', q_file='public_left_q8.pt', r_file='public_right_r4.pt')
    if variant == 'WT':
        return dict(k=8, r=4, geometry_dir='data/geometry_g27/WT', q_file='public_left_q8.pt', r_file='public_right_r4.pt')
    if variant == 'R32':
        return dict(k=8, r=4, geometry_dir='data/geometry_g27/R32', q_file=f'random_left_q8_s{seed}.pt', r_file=f'random_right_r4_s{seed}.pt')
    return dict(k=None, r=None, geometry_dir=None, q_file=None, r_file=None)


def scale_key(variant, seed):
    return f'R32_s{seed}' if variant == 'R32' else variant


def rid(variant, stage, eps, core, tail, sc, seed):
    return f'G27Q_PMC_{variant}_{stage}_e{eps}_{core}_{tail}_{sc}_R{seed}'


def row(variant, stage, eps, core, tail, sc, seed):
    """One declared run. stage public: public_train -> public_select, seed 13; formal: private_train -> confirmation.
    sc: 'q' = 0.05 / q90 of the arm's public tail-gradient norm, 'one' = 1; F has no tail (tail = sc = 'none')."""
    a, p = arm(variant), PRIVACY['PMC']
    if stage not in ('public', 'formal') or eps not in (1, 3, 8, 'inf') or core not in CORE:
        raise ValueError('undeclared row')
    if (a == 'F') != (tail == 'none' == sc) or (a != 'F' and (sc not in ('q', 'one') or tail not in (EW if a == 'E' else TAIL))):
        raise ValueError('undeclared tail')
    if stage == 'public' and seed != 13:
        raise ValueError('public selection uses seed 13')
    tail_scale = None if a == 'F' else (1. if sc == 'one' else read_json(SCALES)[scale_key(variant, seed if stage == 'formal' else 13)]['scale'])
    return dict(run_id=rid(variant, stage, eps, core, tail, sc, seed), task='PMC', model='qwen2.5-0.5b', method='fixed_r1', arm=a,
                variant=variant, stage=stage, eps=eps, sigma=0. if eps == 'inf' else p['sigma'][eps], nonprivate=eps == 'inf',
                N=p['N'], q=p['q'], T=p['T'], delta=p['delta'], C=p['C'], seed=seed, init_seed=seed,
                core_candidate=core, learning_rate=CORE[core], tail_candidate=tail,
                tail_learning_rate=None if a == 'F' else (EW if a == 'E' else TAIL)[tail], scale_candidate=sc, tail_scale=tail_scale,
                p_lr_multiplier=1., microbatch=MB[a], eval_batch=1, max_steps=None,
                train_split='public_train' if stage == 'public' else 'private_train',
                eval_splits=['public_select'] if stage == 'public' else ['confirmation'], **files(variant, seed if stage == 'formal' else 13))


def write(r):
    path = ROOT / 'configs' / f"{r['run_id']}.json"
    if path.exists():
        if read_json(path) != r:
            raise ValueError(f'{path} differs from the declared row')
    else:
        dump(path, r)
    return path


class Fixed(QwenDP):
    def __init__(self, row):
        super().__init__('frozen', 'PMC', row)   # Table 1's DP-FEPS block (d, p, q/k/v biases), no tail
        self.arm = row['arm']
        self.P = {k[2:]: self.theta.pop(k) for k in [k for k in self.theta if k.startswith('P:')]}
        for k in [k for k in self.group if k.startswith('P:')]:
            del self.group[k], self.mult[k]
        dev = self.E0.device
        if self.arm == 'E':
            self._add('T:wte.weight', self.E0.detach().clone(), 'vocab')
        elif self.arm == 'H':
            geo, k, r = ROOT / row['geometry_dir'], row['k'], row['r']
            self.Q = torch.load(geo / row['q_file'], weights_only=True)[:, :k].to(dev).float().contiguous()
            self.R = torch.load(geo / row['r_file'], weights_only=True)[:, :r].to(dev).float().contiguous()
            if self.Q.shape != (self.V, k) or self.R.shape != (self.h, r):
                raise ValueError('basis dimensions differ')
            self.has_tail = True
            self._add('H:A', torch.zeros(k, r, device=dev), 'vocab')

    def _linear_forward(self, name, original):
        def forward(x):
            y = original(x)
            d, p = self.cur['D:' + name], self.P[name]
            return y + ((x @ p)[..., None] * d if self.adapt[name] == 'right' else (x @ d)[..., None] * p)
        return forward


class FixedTrainer(Trainer):
    def __init__(self, model, row):
        super().__init__(model, row)
        grouped = model.arm != 'F'
        self.scale = float(row['tail_scale']) if grouped else None
        self.caps = dict(block=self.C * math.sqrt(.99), vocab=.1 * self.C) if grouped else dict(block=self.C)
        assert abs(sum(c * c for c in self.caps.values()) - self.C ** 2) < 1e-12 * self.C ** 2   # privacy: total sensitivity C


def block_formula():
    c = read_json(SOURCE / 'materials/models/qwen2.5-0.5b/config.json')
    h, layers, ff = c['hidden_size'], c['num_hidden_layers'], c['intermediate_size']
    kv = h // c['num_attention_heads'] * c['num_key_value_heads']
    shapes = [(h, h), (kv, h), (kv, h), (h, h), (ff, h), (ff, h), (h, ff)]
    return layers * (h + 2 * kv) + layers * sum(max(o, i) for o, i in shapes), c['vocab_size'] * h


def build(config):
    setup()
    m = Fixed(config)
    block, word = block_formula()
    expected = dict(block=block, vocab={'F': 0, 'E': word, 'H': (config['k'] or 0) * (config['r'] or 0)}[config['arm']])
    if m.counts() != expected or len(m.P) != 7 * m.net.config.num_hidden_layers:
        raise SystemExit(f'STOP coordinate mismatch: code {m.counts()} formula {expected}')
    return m


def approved(config):
    return AUTH.exists() and config['run_id'] in read_json(AUTH)['run_ids']


def run(path, two_steps=False):
    config = read_json(path)
    check_run_id(config['run_id'])
    if config != row(config['variant'], config['stage'], config['eps'], config['core_candidate'], config['tail_candidate'],
                     config['scale_candidate'], config['seed']):
        raise ValueError(f"{config['run_id']}: config differs from the declared row")
    p = PRIVACY['PMC']
    assert (config['N'], config['q'], config['delta'], config['C'], config['T']) == (p['N'], p['q'], p['delta'], p['C'], p['T'])
    assert config['sigma'] == (0. if config['eps'] == 'inf' else p['sigma'][config['eps']]) and config['nonprivate'] == (config['eps'] == 'inf')
    if config['stage'] == 'formal' and (two_steps or not approved(config)):
        raise SystemExit(f"{config['run_id']}: formal run needs the G27Q authorization (and all steps)")
    if two_steps:
        config = dict(config, max_steps=2, run_id=config['run_id'] + '_2steps')
    rid_ = config['run_id']
    train = load(config['train_split'])
    assert len(train) == config['N']
    if config['stage'] == 'formal':
        public = [r for s in ('public_basis', 'public_train', 'public_select') for r in load(s)]
        assert (not {r['id'] for r in train} & {r['id'] for r in public}
                and not {tuple(r['input_ids']) for r in train} & {tuple(r['input_ids']) for r in public})
    evals = {s: load(s) for s in config['eval_splits']}
    if any(len(v) != EVAL_SIZE['PMC', s] for s, v in evals.items()):
        raise ValueError('evaluation split sizes differ')
    out = ROOT / 'results' / rid_
    out.mkdir()
    dump(out / 'config.json', config)
    model = build(config)
    trainer = FixedTrainer(model, config)
    steps = config['T'] if config['max_steps'] is None else config['max_steps']
    start = time.perf_counter()
    with (out / 'events.jsonl').open('x') as stream:
        for step in range(1, steps + 1):
            tick = time.perf_counter()
            info = trainer.step([train[i] for i in trainer.sample(len(train))])
            torch.cuda.synchronize()
            stream.write(json.dumps(dict(step=step, seconds=time.perf_counter() - tick, **info)) + '\n')
            stream.write(json.dumps(dict(event='accountant_commit', step=step, q=config['q'], sigma=config['sigma'])) + '\n')
            stream.flush()
    seconds = time.perf_counter() - start
    evaluations = {s: evaluate(model, v, config['eval_batch'], out / f'evaluation_{s}.jsonl') for s, v in evals.items()}
    dump(out / 'metrics.json', dict(status='complete', run_id=rid_, steps=steps, accountant_events=steps, training_seconds=seconds,
                                    mean_step_seconds=seconds / steps, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                                    coordinates=model.counts(), evaluations=evaluations))
    if not result_ok(config):
        raise ValueError('result validation failed')
    print('DONE', rid_, evaluations, flush=True)


def authorize(words):
    """Formal eps-3 runs of every Figure-5 variant and the three references, at any declared candidate (the queue picks one per group)."""
    ids = []
    for v in ['F', 'E', 'H32', *FIG5, 'WT']:
        a = arm(v)
        for c in CORE:
            for t in (['none'] if a == 'F' else list(EW if a == 'E' else TAIL)):
                for sc in (['none'] if a == 'F' else ['q', 'one']):
                    ids += [rid(v, 'formal', 3, c, t, sc, s) for s in SEEDS]
    record = read_json(AUTH) if AUTH.exists() else dict(approvals=[], run_ids=[])
    record['approvals'].append(dict(time=time.strftime('%Y-%m-%d %H:%M:%S %Z'), user_words=words,
                                    scope='Qwen2.5-0.5B PubMed private_train -> confirmation (same files as G19 / G25), eps 3, Figure-5 variants and F / E / H32 references, 5 seeds'))
    record['run_ids'] = sorted(set(record['run_ids']) | set(ids))
    dump(AUTH, record)
    print(len(record['run_ids']), 'authorized run ids')


# ---- public geometry and scales ----
def orient(x):
    return x * x[x.abs().argmax(0), torch.arange(x.shape[1], device=x.device)].sign()


def ortho_error(x):
    return float((x.double().T @ x.double() - torch.eye(x.shape[1], dtype=torch.float64, device=x.device)).abs().max())


def tied_gradient(net, w, record):
    """G19 geometry(): gradient of the record's mean next-token CE w.r.t. the tied embedding (both ends)."""
    ids = torch.tensor(record['input_ids'], device=w.device)[None]
    loss = F.cross_entropy(net(input_ids=ids, use_cache=False).logits[0, :-1], ids[0, 1:])
    g, = torch.autograd.grad(loss, (w,))
    return g.detach()


def basis_net():
    setup()
    net = load_model(); net.eval()
    w = net.model.embed_tokens.weight; w.requires_grad_(True)
    rows = load('public_basis'); assert len(rows) == 64
    return net, w, rows


def geometry():
    """G19 geometry() (eigendecomposition of G^T G of the mean public_basis gradient, G19 sign rule) with 256 / 128 columns; random
    orthonormal Q8 / R4 per seed (generator 900000 + seed); singular vectors of the pretrained embedding."""
    OUT.mkdir(parents=True, exist_ok=False)
    net, w, rows = basis_net(); dev = w.device
    acc = torch.zeros(w.shape, dtype=torch.float64, device=dev)
    for r in rows:
        acc.add_(tied_gradient(net, w, r).double())
    acc.div_(64)
    eig, vec = torch.linalg.eigh(acc.T @ acc); idx = eig.argsort(descending=True)[:256]; top = eig[idx]
    right = orient(vec[:, idx]); assert bool((top > 0).all())
    q = (acc @ right / top.sqrt()[None]).float().contiguous(); rr = right[:, :128].float().contiguous()
    assert max(ortho_error(q), ortho_error(rr)) < 1e-5
    (OUT / 'size').mkdir(); torch.save(q.cpu(), OUT / 'size/public_left_q256.pt'); torch.save(rr.cpu(), OUT / 'size/public_right_r128.pt')
    g19 = ROOT / G19_GEOMETRY
    q8, r4 = (torch.load(g19 / f, weights_only=True).to(dev).double() for f in ('public_left_q8.pt', 'public_right_r4.pt'))
    cos = lambda a, b: float(((a.double() * b).sum(0) / (a.double().norm(dim=0) * b.norm(dim=0))).min())
    info = dict(size=dict(k=256, r=128, eigenvalues_top8=top[:8].tolist(), min_cos_Q8=cos(q[:, :8], q8), min_cos_R4=cos(rr[:, :4], r4)))
    print('SIZE', info['size'], flush=True)
    assert min(info['size']['min_cos_Q8'], info['size']['min_cos_R4']) > .9998   # nested: the first 8 / 4 are G19's H32 directions
    del acc
    E = w.detach().double()
    ev, V = torch.linalg.eigh(E.T @ E); idx = ev.argsort(descending=True)[:8]
    right = orient(V[:, idx]); left = orient(E @ right / ev[idx].sqrt()[None])
    wq, wr = left.float().contiguous(), right[:, :4].float().contiguous(); assert max(ortho_error(wq), ortho_error(wr)) < 1e-5
    (OUT / 'W32').mkdir(); torch.save(wq.cpu(), OUT / 'W32/weight_svd_left_q8.pt'); torch.save(wr.cpu(), OUT / 'W32/weight_svd_right_r4.pt')
    info['W32'] = dict(singular_values_top8=ev[idx].sqrt().tolist())
    (OUT / 'R32').mkdir()
    for s in SEEDS:
        g = torch.Generator().manual_seed(900000 + s)
        lq, _ = torch.linalg.qr(torch.randn(E.shape[0], 8, generator=g, dtype=torch.float64))
        rq, _ = torch.linalg.qr(torch.randn(E.shape[1], 4, generator=g, dtype=torch.float64))
        torch.save(lq.float().contiguous(), OUT / f'R32/random_left_q8_s{s}.pt'); torch.save(rq.float().contiguous(), OUT / f'R32/random_right_r4_s{s}.pt')
    info['R32'] = dict(seeds=list(SEEDS), rule='QR of a Gaussian matrix, generator seed 900000 + run seed')
    dump(OUT / 'metadata.json', dict(status='complete', model='qwen2.5-0.5b', task='PMC', accessed_split='public_basis', **info))


def scales():
    """q90 over the 64 public_basis records of the per-record tail-gradient norm at the pretrained model (A = 0, d = 0): E -> ||G_i||,
    H variants -> ||Q^T G_i R||; scale = 0.1 C / q90 = 0.05 / q90 (G19 / G13 rule)."""
    assert not SCALES.exists()
    net, w, rows = basis_net(); dev = w.device
    bases = {v: files(v, 13) for v in ['H32', 'K32768', 'W32']} | {f'R32_s{s}': files('R32', s) for s in SEEDS}
    qr = {key: tuple(torch.load(ROOT / f['geometry_dir'] / f[x], weights_only=True).to(dev).double() for x in ('q_file', 'r_file')) for key, f in bases.items()}
    norms = {n: [] for n in ['E', 'H32', 'W32', *SIZES, *[f'R32_s{s}' for s in SEEDS]]}
    for rec in rows:
        g = tied_gradient(net, w, rec).double()
        norms['E'].append(float(g.norm()))
        full = qr['K32768'][0].T @ g @ qr['K32768'][1]
        for n, (k, r) in SIZES.items():
            norms[n].append(float(full[:k, :r].norm()))
        for n in ['H32', 'W32', *[f'R32_s{s}' for s in SEEDS]]:
            norms[n].append(float((qr[n][0].T @ g @ qr[n][1]).norm()))
    res = {}
    for n, v in norms.items():
        q90 = float(torch.quantile(torch.tensor(v, dtype=torch.float64), .9, interpolation='linear'))
        res[n] = dict(q90=q90, scale=.1 * PRIVACY['PMC']['C'] / q90)
        print('SCALE', n, q90, res[n]['scale'], flush=True)
    g19 = read_json(ROOT / G19_GEOMETRY / 'metadata.json')
    print('H32 q90 vs G19 metadata', res['H32']['q90'], g19['q90_tail_norm'], flush=True)
    assert abs(res['H32']['q90'] / g19['q90_tail_norm'] - 1) < 1e-4
    dump(SCALES, res)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'run':
        run(sys.argv[2], '--two-steps' in sys.argv[3:])
    elif mode == 'authorize':
        authorize(' '.join(sys.argv[2:]))
    elif mode == 'config':   # variant stage eps core tail sc seed
        v, st, e, c, t, sc, sd = sys.argv[2:9]
        print(write(row(v, st, e if e == 'inf' else int(e), c, t, sc, int(sd))))
    else:
        dict(geometry=geometry, scales=scales)[mode]()
