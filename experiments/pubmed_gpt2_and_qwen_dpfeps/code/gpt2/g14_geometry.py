"""G14 public geometry for the vocabulary component of DP-FEPS on GPT-2 (public_basis only, 64 records, pretrained GPT-2, eval mode).
Same recipe as RoBERTa (prepare_phase3_geometry / g13_geometry): unweighted mean of the per-record tied-embedding gradient G (V x h);
R = top-4 right singular vectors, Q = top-8 left singular vectors (via the h x h Gram matrix, sign fixed by the largest entry);
public clipping scale s = 0.1*C / q90 of ||Q^T G_i R||_F (linear quantile), i.e. 90% of public records are not clipped at 0.1*C.
PMC reuses the G12 geometry (phase-18 recipe, same rule; scale 0.003922566 at C = 0.5).
  python g14_geometry.py SST2|MNLI   -> data/<task>/geometry/{public_left_q8.pt, public_right_r4.pt, metadata.json}
"""
import sys
import torch
from g14_common import ROOT, PRIVACY, dump
from g14_data import load, label_ids
from g14_model import Gpt2DP, batch


def orient(x):
    positions = x.abs().argmax(dim=0)
    return x * x[positions, torch.arange(x.shape[1], device=x.device)].sign()


def check_orthonormal(x):
    err = float((x.double().T @ x.double() - torch.eye(x.shape[1], dtype=torch.float64, device=x.device)).abs().max())
    assert err < 1e-5
    return err


def per_record_gradients(task, rows):
    from g14_common import tokenizer
    m = Gpt2DP('adam', task, dict(init_seed=13, seed=13), None if task == 'PMC' else label_ids(tokenizer(), task)); m.net.eval()
    w = m.theta['T:wte.weight'].requires_grad_(True); dev = w.device
    for r in rows:
        ids, pos, lab = batch([r], dev)
        g, = torch.autograd.grad(m.record_loss(m.theta, ids[0], pos[0], lab[0], None), (w,)); assert bool(torch.isfinite(g).all())   # eval mode: no dropout key
        yield g.detach().double()


def run(task):
    rows = load(task, 'public_basis'); assert len(rows) == 64
    acc = None
    for g in per_record_gradients(task, rows):
        acc = g.clone() if acc is None else acc.add_(g)
    acc /= len(rows)
    gram = acc.T @ acc; eig, vec = torch.linalg.eigh(gram); idx = torch.argsort(eig, descending=True)[:8]; top = eig[idx]
    right = orient(vec[:, idx]); Q = (acc @ right / top.sqrt()[None, :]).float().contiguous(); R = right[:, :4].float().contiguous()
    errs = (check_orthonormal(Q), check_orthonormal(R))
    norms = [float((Q.double().T @ g @ R.double()).norm()) for g in per_record_gradients(task, rows)]
    q90 = float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear')); C = PRIVACY[task]['C']
    out = ROOT / f'data/{task}/geometry'; out.mkdir(exist_ok=False)
    torch.save(Q.cpu(), out / 'public_left_q8.pt'); torch.save(R.cpu(), out / 'public_right_r4.pt')
    dump(out / 'metadata.json', dict(task=task, model='gpt2', accessed_split='public_basis', records=len(rows), rule='SVD of the unweighted mean tied-embedding gradient; Q8 / R4',
                                     clipping_scale_rule='0.1*C / q90(||Q^T G_i R||)', C=C, q90_tail_norm=q90, scale=.1 * C / q90, top_eigenvalues=top.tolist(),
                                     orthonormality_error=errs, public_record_tail_gradient_norms=norms))
    print(task, 'q90', q90, 'scale', .1 * C / q90, 'orth', errs)


if __name__ == '__main__':
    run(sys.argv[1])
