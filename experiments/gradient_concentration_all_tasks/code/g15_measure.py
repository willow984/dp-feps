"""G15 CPU measurement. The A/B calculations follow the G11 Figure 2 measurement."""
import argparse, json, sys, time
from pathlib import Path

from g15_common import CAUSAL, MODEL_PATH, MODELS, P23, PROTOCOL, ROOT, TASKS, dump, public

sys.path.insert(0, str(P23 / 'code'))
from settings import model as load_roberta
import classification, fields, phase16_mnli, phase21_bert
from pubmed_v1.mlm import mlm_record_loss
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SEEDS = (13, 42, 2026, 7, 1234)
LADDER_R = (1, 2, 4, 8, 16, 32, 64, 128, 256)
EXTRA_KR = ((16, 4), (16, 8))
DEV = 'cpu'
DT = torch.float64
REFERENCE = Path('/home/ly/projects/H32_1022/analysis/observation_concentration_20261102/outputs/concentration_roberta-base.json')
WORDS = {'SST2': (' terrible', ' great'), 'MNLI': (' Yes', ' Maybe', ' No')}


def load_model(name):
    if name in CAUSAL:
        net = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH[name]), local_files_only=True,
                                                   torch_dtype=torch.float32, attn_implementation='eager').to(DEV)
    elif name == 'bert-base-uncased':
        net = phase21_bert.load(13, device=DEV)
    else:
        net = load_roberta(13, device=DEV, model_name=name)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    w = net.get_input_embeddings().weight
    if net.get_output_embeddings().weight is not w:
        raise RuntimeError(f'{name}: input/output embeddings must be tied')
    w.requires_grad_(True)
    return net, w


def objective(task, name):
    if name not in CAUSAL:
        if task == 'SST2':
            return classification.record_loss
        if task == 'MNLI':
            return phase16_mnli.record_loss
        if name == 'bert-base-uncased':
            return phase21_bert.loss_fn
        return lambda n, r: mlm_record_loss(n, fields.raw_view(r))

    if task in ('SST2', 'MNLI'):
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH[name]), local_files_only=True)
        encoded = [tokenizer.encode(w, add_special_tokens=False) for w in WORDS[task]]
        assert all(len(ids) == 1 for ids in encoded), (name, task, encoded)
        labels = [ids[0] for ids in encoded]

        def label_loss(n, r):
            x = torch.tensor([r['input_ids']])
            hidden = n.base_model(input_ids=x, use_cache=False)[0][0, -1:]
            logits = hidden @ n.lm_head.weight[labels].T
            return F.cross_entropy(logits, torch.tensor([r['label']]))

        return label_loss

    def next_token_loss(n, r):
        x = torch.tensor([r['input_ids']])
        hidden = n.base_model(input_ids=x, use_cache=False)[0][0]
        return F.cross_entropy(n.lm_head(hidden[:-1]), x[0, 1:])

    return next_token_loss


def record_grad(net, w, loss, rec):
    g, = torch.autograd.grad(loss(net, rec), (w,))
    if not torch.isfinite(g).all():
        raise RuntimeError('Nonfinite gradient')
    return g.detach().to(DT)


def reference_spaces():
    def pair(directory, q, r):
        return tuple(torch.load(directory / f, weights_only=True).double() for f in (q, r))

    geom = P23 / 'data/geometry/roberta-base'
    ctrl = P23 / 'data/geometry_phase22/PM/roberta-base'
    spaces = {'H32': pair(geom, 'public_left_q8.pt', 'public_right_r4.pt'),
              'W32': pair(ctrl, 'weight_svd_left_q8.pt', 'weight_svd_right_r4.pt')}
    for seed in SEEDS:
        spaces[f'R32_s{seed}'] = pair(ctrl, f'random_left_q8_s{seed}.pt', f'random_right_r4_s{seed}.pt')
    return spaces


def compare_reference(result):
    ref = json.loads(REFERENCE.read_text())
    errors = {}
    for section in ('public_holdout', 'public_insample', 'weight_holdout', 'random_expected',
                    'locked_holdout', 'locked_insample'):
        for key, expected in ref['A'][section].items():
            value = result['A'][section][key]
            errors[f'{section}/{key}'] = abs(value - expected) / abs(expected)
    for key in ('H32', 'W32', 'R32_mean', 'Ew', *(f'R32_s{s}' for s in SEEDS)):
        for metric in ('rho0', 'rho'):
            expected = ref['B'][key][metric]
            errors[f'{key}/{metric}'] = abs(result['B'][key][metric] - expected) / abs(expected)
    worst = max(errors, key=errors.get)
    print(f'PubMed CPU reproduction: max_rel_error={errors[worst]:.12g} at {worst}', flush=True)
    assert errors[worst] <= 1e-4, (worst, errors[worst])


def svd_dirs(gbar, kmax):
    """Right vectors from eigh(G^T G); left = G R / sigma (the H32 recipe)."""
    eig, vec = torch.linalg.eigh(gbar.T @ gbar)
    idx = torch.argsort(eig, descending=True)[:kmax]
    eig, right = eig[idx], vec[:, idx]
    keep = eig > eig[0] * 1e-14
    left = (gbar @ right[:, keep]) / eig[keep].sqrt()[None, :]
    return left, right[:, keep].contiguous(), eig


def random_pair(V, h, seed):
    gen = torch.Generator().manual_seed(seed)
    q = torch.linalg.qr(torch.randn(V, 8, generator=gen, dtype=DT))[0]
    r = torch.linalg.qr(torch.randn(h, 4, generator=gen, dtype=DT))[0]
    return q.to(DEV), r.to(DEV)


def capture_table(qk, rk, gbar):
    mtx = qk.T @ (gbar @ rk)
    tot = float((gbar * gbar).sum())
    res = {}
    for k, r in [(2 * r, r) for r in LADDER_R] + list(EXTRA_KR):
        if k <= mtx.shape[0] and r <= mtx.shape[1]:
            res[f'{k}x{r}'] = float((mtx[:k, :r] ** 2).sum()) / tot
    return res


def clip(x, cap):
    n = float(x.norm())
    return x * min(1.0, cap / n) if n > 0 else x


def q90(vals):
    return float(torch.quantile(torch.tensor(vals, dtype=DT), .9, interpolation='linear'))


def run(task, name):
    torch.set_num_threads(24)
    C, SIGMA, DIVISOR = PROTOCOL[task]
    VOCAB_CAP = .1 * C
    TAU2 = (SIGMA * C / DIVISOR) ** 2
    t0 = time.time()
    net, w = load_model(name)
    V, h = w.shape
    loss = objective(task, name)
    basis = public(task, name, 'public_basis')
    if len(basis) != 64:
        raise RuntimeError('public_basis must have 64 records')

    # ---- basis pass 1: mean gradient -> public directions ----
    gbar_basis = torch.zeros((V, h), dtype=DT, device=DEV)
    for i, rec in enumerate(basis):
        gbar_basis += record_grad(net, w, loss, rec)
        if i % 16 == 0:
            print(f'[{name}] basis-1 {i}/64  {time.time() - t0:.0f}s', flush=True)
    gbar_basis /= len(basis)
    kmax = min(h, 2 * max(LADDER_R))
    p_left, p_right, p_eig = svd_dirs(gbar_basis, kmax)

    e0 = w.detach().to(DT)
    if task == 'PM':
        u, s_e0, vh = torch.linalg.svd(e0, full_matrices=False)
        w_left, w_right = u[:, :kmax].contiguous(), vh[:kmax].T.contiguous()
        del u, vh
        spaces = reference_spaces()
    else:
        w_left, w_right, eig = svd_dirs(e0, kmax)
        s_e0 = eig.sqrt()
        spaces = {'H32': (p_left[:, :8].contiguous(), p_right[:, :4].contiguous()),
                  'W32': (w_left[:, :8].contiguous(), w_right[:, :4].contiguous())}
        for seed in SEEDS:
            spaces[f'R32_s{seed}'] = random_pair(V, h, seed)
    del e0
    print(f'[{task}/{name}] directions ready {time.time() - t0:.0f}s', flush=True)

    # ---- basis pass 2: per-record coefficients -> clipping scales ----
    full_norm, coef = [], {k: [] for k in spaces}
    for i, rec in enumerate(basis):
        gd = record_grad(net, w, loss, rec)
        full_norm.append(float(gd.norm()))
        for k, (q, r) in spaces.items():
            coef[k].append(q.T @ (gd @ r))
        if i % 16 == 0:
            print(f'[{name}] basis-2 {i}/64  {time.time() - t0:.0f}s', flush=True)
    t_basis = time.time() - t0
    scales = {k: VOCAB_CAP / q90([float(c.norm()) for c in coef[k]]) for k in spaces}
    scales['Ew'] = VOCAB_CAP / q90(full_norm)
    hold = public(task, name, 'public_select')
    expected = 384 if task == 'MNLI' else 256
    if len(hold) != expected:
        raise ValueError((task, name, len(hold), expected))
    half = len(hold) // 2
    gsum = [torch.zeros((V, h), dtype=DT, device=DEV) for _ in range(2)]
    ew_sum = [torch.zeros((V, h), dtype=DT, device=DEV) for _ in range(2)]
    hold_coef = {k: [] for k in spaces}
    hold_norm, hold_capture = [], {k: [] for k in spaces}
    t1 = time.time()
    for i, rec in enumerate(hold):
        part = 0 if i < half else 1
        gd = record_grad(net, w, loss, rec)
        n = float(gd.norm())
        hold_norm.append(n)
        gsum[part] += gd
        ew_sum[part].add_(gd, alpha=scales['Ew'] * min(1.0, VOCAB_CAP / (scales['Ew'] * n)))
        for k, (q, r) in spaces.items():
            c = q.T @ (gd @ r)
            hold_coef[k].append(c)
            hold_capture[k].append(float((c ** 2).sum()) / n ** 2)
        if i % 32 == 0:
            print(f'[{name}] hold {i}/{len(hold)}  {time.time() - t0:.0f}s', flush=True)
    t_hold = time.time() - t1
    del gd
    gbar_hold = (gsum[0] + gsum[1]) / len(hold)
    gsum[0] /= half
    gsum[1] /= len(hold) - half
    halves = gsum

    def fr(q, r, g):
        return float(((q.T @ (g @ r)) ** 2).sum()) / float((g * g).sum())

    # ---- A. capture curves ----
    pub_hold = capture_table(p_left, p_right, gbar_hold)
    res_a = dict(
        public_holdout=pub_hold,
        public_insample=capture_table(p_left, p_right, gbar_basis),
        weight_holdout=capture_table(w_left, w_right, gbar_hold),
        random_expected={k: int(k.split('x')[0]) * int(k.split('x')[1]) / (V * h) for k in pub_hold},
        locked_holdout={k: fr(q, r, gbar_hold) for k, (q, r) in spaces.items()},
        locked_insample={k: fr(q, r, gbar_basis) for k, (q, r) in spaces.items()},
        per_record_capture_median={k: float(torch.tensor(v).median()) for k, v in hold_capture.items()},
        basis_spectrum_energy_share=(p_eig / float((gbar_basis * gbar_basis).sum())).tolist()[:64],
        e0_top_singular_values=s_e0[:16].tolist(),
    )

    # ---- B. one-step alignment (cross-fitted halves) ----
    def coef_space_metrics(k):
        q, r = spaces[k]
        out = []
        for a, b in ((0, 1), (1, 0)):
            rows = range(0, half) if a == 0 else range(half, len(hold))
            m = torch.stack([clip(scales[k] * hold_coef[k][i], VOCAB_CAP) for i in rows]).mean(0)
            gb = halves[b]
            dot = float((q.T @ (gb @ r) * m).sum())
            gn, mn2, d = float(gb.norm()), float((m * m).sum()), m.numel()
            out.append(dict(rho0=dot / (gn * mn2 ** .5), rho=dot / (gn * (mn2 + d * TAU2) ** .5),
                            snr=mn2 / (d * TAU2), mean_query_norm=mn2 ** .5, dim=d))
        return {key: (out[0][key] + out[1][key]) / 2 for key in out[0]}

    res_b = {k: coef_space_metrics(k) for k in spaces}
    ew = []
    for a, b in ((0, 1), (1, 0)):
        m = ew_sum[a] / (half if a == 0 else len(hold) - half)
        gb = halves[b]
        dot, gn, mn2, d = float((gb * m).sum()), float(gb.norm()), float((m * m).sum()), V * h
        ew.append(dict(rho0=dot / (gn * mn2 ** .5), rho=dot / (gn * (mn2 + d * TAU2) ** .5),
                       snr=mn2 / (d * TAU2), mean_query_norm=mn2 ** .5, dim=d))
        del m
    res_b['Ew'] = {key: (ew[0][key] + ew[1][key]) / 2 for key in ew[0]}
    res_b['F'] = dict(rho0=0.0, rho=0.0, snr=0.0, mean_query_norm=0.0, dim=0)
    rseeds = [res_b[f'R32_s{s}'] for s in SEEDS]
    res_b['R32_mean'] = {key: sum(x[key] for x in rseeds) / len(rseeds) for key in rseeds[0]}

    result = dict(
        model=name, task=task, V=V, h=h, created=time.strftime('%Y-%m-%d %H:%M:%S'),
        accessed_splits=['public_basis', 'public_select'], private_or_confirmation_access=False, training=False,
        protocol=dict(C=C, sigma=SIGMA, divisor=DIVISOR, vocab_cap=VOCAB_CAP, tau2=TAU2),
        holdout_records=len(hold), scales=scales, A=res_a, B=res_b,
        norms=dict(basis_full_median=float(torch.tensor(full_norm).median()),
                   hold_full_median=float(torch.tensor(hold_norm).median()),
                   gbar_hold_norm=float(gbar_hold.norm()), gbar_basis_norm=float(gbar_basis.norm())),
        seconds=dict(basis=t_basis, holdout=t_hold, total=time.time() - t0),
        threads=torch.get_num_threads(),
    )
    if task == 'PM':
        compare_reference(result)
    else:
        out = ROOT / 'outputs' / task / f'concentration_{name}.json'
        dump(out, result)
        print(f'[{task}/{name}] wrote {out} {result["seconds"]["total"]:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('model', choices=MODELS)
    args = parser.parse_args()
    run(args.task, args.model)
