"""G11: tied-embedding gradient concentration for GPT-2 and Qwen2.5-1.5B (public data only, no training).

Same measurement as H32_1022/analysis/observation_concentration_20261102/scripts/measure_concentration.py
(parts A and B; part C is skipped). Directions are computed here: public SVD from the 64 public_basis gradients,
weight SVD of E0, five seeded random pairs. GPT-2 is checked against the phase-18 locked directions and scale.
"""
import argparse, json, os, time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

W = Path(__file__).resolve().parents[1]
P18 = Path('/home/ly/projects/DP-GRAPE/dpgrape_gpt2_phase18_generation_4090_20261025')
MODELS = {
    'gpt2': dict(path=P18 / 'materials/models/gpt2', locked=P18 / 'data/geometry/PMC',
                 locked_scale=0.00392256621913767),
    'qwen2.5-1.5b': dict(path=W / 'materials/models/qwen2.5-1.5b', locked=None, locked_scale=None),
}
# PubMed protocol, identical to the RoBERTa measurement.
C, SIGMA, DIVISOR = 0.5, 5.692702765576543, 256
VOCAB_CAP = 0.1 * C
TAU2 = (SIGMA * C / DIVISOR) ** 2
SEEDS = (13, 42, 2026, 7, 1234)
LADDER_R = (1, 2, 4, 8, 16, 32, 64, 128, 256)
EXTRA_KR = ((16, 4), (16, 8))
DEV = 'cuda:0'
DT = torch.float64


def load_model(name):
    net = AutoModelForCausalLM.from_pretrained(str(MODELS[name]['path']), local_files_only=True,
                                               torch_dtype=torch.float32, attn_implementation='eager').to(DEV)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    w = net.get_input_embeddings().weight
    if net.lm_head.weight is not w or getattr(net.lm_head, 'bias', None) is not None:
        raise RuntimeError(f'{name}: lm_head is not tied to the input embedding')
    w.requires_grad_(True)
    return net, w


def record_grad(net, w, rec):
    """Mean next-token cross-entropy over positions 1..L-1 (phase-18 PMC loss)."""
    x = torch.tensor([rec['input_ids']], device=DEV)
    hidden = net.base_model(input_ids=x, use_cache=False)[0][0]
    loss = F.cross_entropy(net.lm_head(hidden[:-1]), x[0, 1:], reduction='mean')
    g, = torch.autograd.grad(loss, (w,))
    if not torch.isfinite(g).all():
        raise RuntimeError('Nonfinite gradient')
    return g.detach().to(DT)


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


def data(name, split):
    rows = json.loads((W / f'data/{name}/{split}.json').read_text())
    if any(len(r['input_ids']) != 128 for r in rows):
        raise RuntimeError('every record must have 128 tokens')
    return rows


def run(name, limit_hold=None):
    t0 = time.time()
    net, w = load_model(name)
    V, h = w.shape
    basis = data(name, 'public_basis')
    if len(basis) != 64:
        raise RuntimeError('public_basis must have 64 records')

    # ---- basis pass 1: mean gradient -> public directions ----
    gbar_basis = torch.zeros((V, h), dtype=DT, device=DEV)
    for i, rec in enumerate(basis):
        gbar_basis += record_grad(net, w, rec)
        if i % 16 == 0:
            print(f'[{name}] basis-1 {i}/64  {time.time() - t0:.0f}s', flush=True)
    gbar_basis /= len(basis)
    kmax = min(h, 2 * max(LADDER_R))
    p_left, p_right, p_eig = svd_dirs(gbar_basis, kmax)

    e0 = w.detach().to(DT)
    w_eig, w_vec = torch.linalg.eigh(e0.T @ e0)
    idx = torch.argsort(w_eig, descending=True)[:kmax]
    w_right = w_vec[:, idx].contiguous()
    w_left = (e0 @ w_right) / w_eig[idx].sqrt()[None, :]
    s_e0 = w_eig[idx].sqrt()
    del e0, w_vec

    spaces = {'H32': (p_left[:, :8].contiguous(), p_right[:, :4].contiguous()),
              'W32': (w_left[:, :8].contiguous(), w_right[:, :4].contiguous())}
    for s in SEEDS:
        spaces[f'R32_s{s}'] = random_pair(V, h, s)
    for k, (q, r) in spaces.items():
        for x in (q, r):
            err = float((x.T @ x - torch.eye(x.shape[1], dtype=DT, device=DEV)).abs().max())
            if err > 1e-8:
                raise RuntimeError(f'{k} not orthonormal ({err})')

    checks = {}
    cfg = MODELS[name]
    if cfg['locked'] is not None:
        lq = torch.load(cfg['locked'] / 'public_left_q8.pt', weights_only=True).to(DEV, DT)
        lr = torch.load(cfg['locked'] / 'public_right_r4.pt', weights_only=True).to(DEV, DT)
        q, r = spaces['H32']
        checks['overlap_with_locked'] = dict(Q=float(((lq.T @ q) ** 2).sum()) / 8,
                                             R=float(((lr.T @ r) ** 2).sum()) / 4)
        print(f'[{name}] overlap with phase-18 locked H32: {checks["overlap_with_locked"]}', flush=True)

    # ---- basis pass 2: per-record coefficients -> clipping scales ----
    full_norm, coef = [], {k: [] for k in spaces}
    for i, rec in enumerate(basis):
        gd = record_grad(net, w, rec)
        full_norm.append(float(gd.norm()))
        for k, (q, r) in spaces.items():
            coef[k].append(q.T @ (gd @ r))
        if i % 16 == 0:
            print(f'[{name}] basis-2 {i}/64  {time.time() - t0:.0f}s', flush=True)
    t_basis = time.time() - t0
    scales = {k: VOCAB_CAP / q90([float(c.norm()) for c in coef[k]]) for k in spaces}
    scales['Ew'] = VOCAB_CAP / q90(full_norm)
    if cfg['locked_scale'] is not None:
        rel = abs(scales['H32'] - cfg['locked_scale']) / cfg['locked_scale']
        checks['h32_scale_rel_err'] = rel
        print(f'[{name}] H32 scale {scales["H32"]:.12g} vs locked {cfg["locked_scale"]:.12g} (rel {rel:.2e})',
              flush=True)
        if rel > 1e-4 or min(checks['overlap_with_locked'].values()) < 0.999:
            raise RuntimeError('GPT-2 does not reproduce phase-18 H32; stop and investigate')

    # ---- public_select pass (256 records, two halves of 128) ----
    hold = data(name, 'public_select')
    if limit_hold:
        hold = hold[:limit_hold]
    half = len(hold) // 2
    gsum = [torch.zeros((V, h), dtype=DT, device=DEV) for _ in range(2)]
    ew_sum = [torch.zeros((V, h), dtype=DT, device=DEV) for _ in range(2)]
    hold_coef = {k: [] for k in spaces}
    hold_norm, hold_capture = [], {k: [] for k in spaces}
    t1 = time.time()
    for i, rec in enumerate(hold):
        part = 0 if i < half else 1
        gd = record_grad(net, w, rec)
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
        model=name, task='PM', V=V, h=h, created=time.strftime('%Y-%m-%d %H:%M:%S'),
        accessed_splits=['public_basis', 'public_select'], private_or_confirmation_access=False, training=False,
        protocol=dict(C=C, sigma=SIGMA, divisor=DIVISOR, vocab_cap=VOCAB_CAP, tau2=TAU2),
        holdout_records=len(hold), scales=scales, checks=checks, A=res_a, B=res_b,
        norms=dict(basis_full_median=float(torch.tensor(full_norm).median()),
                   hold_full_median=float(torch.tensor(hold_norm).median()),
                   gbar_hold_norm=float(gbar_hold.norm()), gbar_basis_norm=float(gbar_basis.norm())),
        seconds=dict(basis=t_basis, holdout=t_hold, total=time.time() - t0),
        peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
    )
    out = W / 'outputs' / f'concentration_{name}{"_LIMITED" if limit_hold else ""}.json'
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f'[{name}] wrote {out}  total {time.time() - t0:.0f}s  peak {result["peak_gib"]:.1f} GiB', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--limit-hold', type=int, default=None, help='smoke test only; output marked LIMITED')
    a = ap.parse_args()
    run(a.model, a.limit_hold)
