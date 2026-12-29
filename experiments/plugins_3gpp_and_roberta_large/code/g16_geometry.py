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




def roberta_gradients(net, rows):
    from torch.nn import functional as F
    weight = net.roberta.embeddings.word_embeddings.weight
    for record in rows:
        ids = torch.tensor([record['input_ids']], device=weight.device)
        attn = torch.tensor([record['attention_mask']], device=weight.device)
        target = torch.tensor(record['targets'], device=weight.device)
        hidden = net.roberta(input_ids=ids, attention_mask=attn)[0]
        logits = net.lm_head(hidden[:, record['masked_positions'], :]).squeeze(0)
        grad, = torch.autograd.grad(F.cross_entropy(logits, target), (weight,))
        yield grad.detach().cpu().double()


def roberta_geometry(name, records):
    """G10 G0 recipe, including CPU float64 accumulation and reduction order."""
    from transformers import RobertaForMaskedLM
    from g16_common import ROOT
    net = RobertaForMaskedLM.from_pretrained(ROOT / 'materials/models' / name, local_files_only=True,
                                             torch_dtype=torch.float32, attn_implementation='eager').cuda().eval()
    net.requires_grad_(False)
    weight = net.roberta.embeddings.word_embeddings.weight
    if weight is not net.lm_head.decoder.weight:
        raise ValueError('Geometry requires the shared embedding gradient')
    weight.requires_grad_(True)
    mean = torch.zeros(weight.shape, dtype=torch.double)
    for g in roberta_gradients(net, records):
        mean.add_(g)
    mean.div_(len(records))
    eig, vec = torch.linalg.eigh(mean.T @ mean)
    idx = torch.argsort(eig, descending=True)[:8]
    right = orient(vec[:, idx])
    q = (mean @ right / eig[idx].sqrt()[None, :]).float().contiguous()
    r = right[:, :4].float().contiguous()
    err = tuple(check_orthonormal(x) for x in (q, r))
    q64, r64 = q.double(), r.double()
    norms = [float((q64.T @ (g @ r64)).norm()) for g in roberta_gradients(net, records)]
    q90 = float(torch.quantile(torch.tensor(norms, dtype=torch.double), .9, interpolation='linear'))
    scale = .1 * PRIVACY['C'] / q90
    return q, r, dict(model=name, split='public_basis', records=len(records),
                      tail_scales={'H32': dict(q90_tail_norm=q90, scale=scale, records=len(records))},
                      orthonormality_error=err)


def geometry():
    import gc
    from transformers import AutoTokenizer
    from g16_common import ROOT, read_json

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    paths = [ROOT / 'materials/models' / name for name in ('roberta-base', 'roberta-large')]
    rb, rl = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in paths]
    if rb.get_vocab() != rl.get_vocab() or rb.all_special_ids != rl.all_special_ids:
        raise ValueError('RoBERTa tokenizers disagree')
    print('tokenizer', len(rb.get_vocab()), 'matching token-id pairs', flush=True)

    records = load('rb', 'public_basis')
    if len(records) != 64:
        raise ValueError('Expected 64 geometry records')
    q, r, meta = roberta_geometry('roberta-base', records)
    ref = data_path('rb') / 'geometry'
    q0, r0 = [torch.load(ref / f, map_location='cpu', weights_only=True)
              for f in ('public_left_q8.pt', 'public_right_r4.pt')]
    def aligned_error(x, y):
        return float((x * (x * y).sum(0).sign() - y).abs().max())
    scale = meta['tail_scales']['H32']['scale']
    old = read_json(ref / 'metadata.json')['tail_scales']['H32']['scale']
    errs = aligned_error(q, q0), aligned_error(r, r0), abs(scale / old - 1.)
    print('geometry rb Q_max_abs R_max_abs scale_rel', *errs, 'scale', scale, flush=True)
    if max(errs) > 1e-5:
        raise SystemExit('STOP: RoBERTa-base geometry does not reproduce G10')
    gc.collect()
    torch.cuda.empty_cache()
    q, r, meta = roberta_geometry('roberta-large', records)
    out = ROOT / 'data/TGPP/roberta-large/geometry'
    out.mkdir(parents=True, exist_ok=False)
    torch.save(q, out / 'public_left_q8.pt')
    torch.save(r, out / 'public_right_r4.pt')
    dump(out / 'metadata.json', meta)
    print('geometry rl', meta, flush=True)


if __name__ == '__main__':
    geometry()
