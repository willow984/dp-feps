"""G27Q Figure 6 (2026-12-19, Claude): public-example count. Q8 / R4 from the first 8 or 16 public_basis records (n8, n16) or the first
256 public_train records (n256), G19 geometry() rule as in g27q.geometry / g27q_wt.geometry; scale = 0.05 / q90 of ||Q^T G_i R|| over the 64
PubMed public_basis records, as for every variant. n64 = H32 (G19's directions).
  python g27q_n.py geometry           -> data/geometry_g27/{n8,n16,n256}/, records/g27q_scales.json gains n8, n16, n256
  python g27q_n.py authorize <words>  -> records/authorization_g27q.json gains the formal eps-3 run ids of n8, n16, n256"""
import os, sys, time
import torch
from g27q import ROOT, OUT, SCALES, AUTH, PRIVACY, CORE, TAIL, SEEDS, read_json, dump, orient, ortho_error, tied_gradient, basis_net, load, rid

SUBSETS = {'n8': ('public_basis', 8), 'n16': ('public_basis', 16), 'n256': ('public_train', 256)}


def geometry():
    net, w, pubmed = basis_net(); dev = w.device
    res = read_json(SCALES); assert not set(SUBSETS) & set(res)
    g19 = ROOT / '../dpgrape_g19_qwen_claude_20261210/data/PMC/geometry'
    pq = torch.load(g19 / 'public_left_q8.pt', weights_only=True).to(dev).double(); pr = torch.load(g19 / 'public_right_r4.pt', weights_only=True).to(dev).double()
    angle = lambda a, b: float(torch.rad2deg(torch.acos(torch.linalg.svdvals(a.double().T @ b).clamp(max=1).min())))
    for name, (split, n) in SUBSETS.items():
        rows = load(split)[:n]; assert len(rows) == n
        acc = torch.zeros(w.shape, dtype=torch.float64, device=dev)
        for r in rows:
            acc.add_(tied_gradient(net, w, r).double())
        acc.div_(n)
        eig, vec = torch.linalg.eigh(acc.T @ acc); idx = eig.argsort(descending=True)[:8]; top = eig[idx]; assert bool((top > 0).all())
        right = orient(vec[:, idx]); q = (acc @ right / top.sqrt()[None]).float().contiguous(); r4 = right[:, :4].float().contiguous()
        assert max(ortho_error(q), ortho_error(r4)) < 1e-5
        (OUT / name).mkdir(exist_ok=False)
        torch.save(q.cpu(), OUT / name / 'public_left_q8.pt'); torch.save(r4.cpu(), OUT / name / 'public_right_r4.pt')
        norms = [float((q.double().T @ tied_gradient(net, w, rec).double() @ r4.double()).norm()) for rec in pubmed]
        q90 = float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear'))
        res[name] = dict(q90=q90, scale=.1 * PRIVACY['PMC']['C'] / q90)
        dump(OUT / name / 'metadata.json', dict(model='qwen2.5-0.5b', direction_records=f'first {n} PubMed {split}', scale_records='PubMed public_basis (64)',
                                               top_eigenvalues=top.tolist(), q90=q90, scale=res[name]['scale'],
                                               max_principal_angle_deg_vs_n64=dict(Q8=angle(q, pq), R4=angle(r4, pr))))
        print(name, 'q90', q90, 'scale', res[name]['scale'], 'max principal angle vs n64 Q8 / R4', angle(q, pq), angle(r4, pr), flush=True)
    tmp = SCALES.with_suffix('.tmp'); dump(tmp, res); os.replace(tmp, SCALES)


def authorize(words):
    ids = [rid(v, 'formal', 3, c, t, sc, s) for v in SUBSETS for c in CORE for t in TAIL for sc in ('q', 'one') for s in SEEDS]
    record = read_json(AUTH)
    record['approvals'].append(dict(time=time.strftime('%Y-%m-%d %H:%M:%S %Z'), user_words=words,
                                    scope='Qwen2.5-0.5B PubMed private_train -> confirmation (same files as G19 / G25), eps 3, Figure-6 variants n8 / n16 / n256, 5 seeds'))
    record['run_ids'] = sorted(set(record['run_ids']) | set(ids))
    dump(AUTH, record)
    print(len(ids), 'run ids added')


if __name__ == '__main__':
    geometry() if sys.argv[1] == 'geometry' else authorize(' '.join(sys.argv[2:]))
