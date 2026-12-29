"""G14 public-gradient geometry, rebuilt for GPT-2 on TGPP public_basis."""
import torch
from g16_common import PRIVACY, data_path, dump
from g16_data import load
from g16_model import Gpt2DP


def orient(x):
    positions = x.abs().argmax(dim=0)
    return x * x[positions, torch.arange(x.shape[1], device=x.device)].sign()


def check_orthonormal(x):
    err = float((x.double().T @ x.double() - torch.eye(x.shape[1], dtype=torch.float64, device=x.device)).abs().max())
    if err >= 1e-5:
        raise ValueError(f'Non-orthonormal basis: {err}')
    return err


def per_record_gradients(m, rows):
    w = m.theta['T:wte.weight'].requires_grad_(True)
    for row in rows:
        record = tuple(x[0] for x in m.batch([row], w.device))
        g, = torch.autograd.grad(m.record_loss(m.theta, record, None), (w,))
        if not bool(torch.isfinite(g).all()):
            raise FloatingPointError(f'Non-finite public gradient: {row["id"]}')
        yield g.detach().double()


def run():
    rows = load('gpt2', 'public_basis')
    if len(rows) != 64:
        raise ValueError('Expected 64 public basis records')
    m = Gpt2DP('adam', dict(seed=13, init_seed=13))
    m.net.eval()
    acc = None
    for g in per_record_gradients(m, rows):
        acc = g.clone() if acc is None else acc.add_(g)
    acc /= len(rows)
    gram = acc.T @ acc; eig, vec = torch.linalg.eigh(gram); idx = torch.argsort(eig, descending=True)[:8]; top = eig[idx]
    right = orient(vec[:, idx]); Q = (acc @ right / top.sqrt()[None, :]).float().contiguous(); R = right[:, :4].float().contiguous()
    errs = (check_orthonormal(Q), check_orthonormal(R))
    norms = [float((Q.double().T @ g @ R.double()).norm()) for g in per_record_gradients(m, rows)]
    q90 = float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear')); C = PRIVACY['C']
    out = data_path('gpt2') / 'geometry'; out.mkdir(exist_ok=False)
    torch.save(Q.cpu(), out / 'public_left_q8.pt'); torch.save(R.cpu(), out / 'public_right_r4.pt')
    dump(out / 'metadata.json', dict(task='TGPP', model='gpt2', accessed_split='public_basis', records=len(rows), rule='SVD of the unweighted mean tied-embedding gradient; Q8 / R4',
                                     clipping_scale_rule='0.1*C / q90(||Q^T G_i R||)', C=C, q90_tail_norm=q90, scale=.1 * C / q90, top_eigenvalues=top.tolist(),
                                     orthonormality_error=errs, public_record_tail_gradient_norms=norms))
    print('TGPP', 'q90', q90, 'scale', .1 * C / q90, 'orth', errs)


if __name__ == '__main__':
    run()
