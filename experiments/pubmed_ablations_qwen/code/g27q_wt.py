"""G27Q WikiText direction (2026-12-19, Claude). The 64 WikiText-2 public_basis records of G7 (RoBERTa tokens, masked-LM format) are
restored to their original token ids (targets put back at the masked positions), decoded with the same RoBERTa tokenizer, and re-tokenized
for Qwen like the PubMed records (EOS + at most 127 tokens). Q8 / R4 = G19 geometry() on these 64 records (next-token loss); the scale is
0.05 / q90 of ||Q^T G_i R|| over the PubMed public_basis, as for every other variant (g27q.scales).
  python g27q_wt.py data      -> data/WT/public_basis.json
  python g27q_wt.py geometry  -> data/geometry_g27/WT/, records/g27q_scales.json gains the key WT"""
import json, os, sys
import torch
from g27q import ROOT, OUT, SCALES, PRIVACY, read_json, dump, orient, ortho_error, tied_gradient, basis_net, load
from g14_common import tokenizer, EOS

G7 = ROOT.parent / 'dpgrape_g7_claude_20261112/engine/data/WT/roberta-base/public_basis.json'
ROBERTA = ROOT.parent / 'dpgrape_goal_claude_20261102/vendor/pretrained_model'
DATA = ROOT / 'data/WT/public_basis.json'


def data():
    from transformers import AutoTokenizer
    rt, qt = AutoTokenizer.from_pretrained(str(ROBERTA), local_files_only=True), tokenizer()
    rows = read_json(G7); assert len(rows) == 64
    out = []
    for r in rows:
        ids = json.loads(r['input_ids']) if isinstance(r['input_ids'], str) else r['input_ids']
        pos = json.loads(r['masked_positions']) if isinstance(r['masked_positions'], str) else r['masked_positions']
        tgt = json.loads(r['targets']) if isinstance(r['targets'], str) else r['targets']
        ids = ids[:int(r['unpadded_length'])]
        assert all(ids[p] == rt.mask_token_id for p in pos) and len(pos) == len(tgt)
        for p, t in zip(pos, tgt):
            ids[p] = t
        assert ids[0] == rt.bos_token_id and rt.mask_token_id not in ids
        body = [t for t in ids if t not in (rt.bos_token_id, rt.eos_token_id, rt.pad_token_id)]
        text = rt.decode(body, clean_up_tokenization_spaces=False)
        assert rt.encode(text, add_special_tokens=False) == body   # lossless round trip
        out.append(dict(task='WT', id=r['id'], input_ids=[EOS] + qt.encode(text, add_special_tokens=False)[:127]))
    DATA.parent.mkdir(exist_ok=False)
    dump(DATA, out)
    n = [len(r['input_ids']) for r in out]
    print('WT records', len(out), 'Qwen tokens min / max', min(n), max(n), flush=True)


def geometry():
    rows = read_json(DATA); assert len(rows) == 64
    net, w, pubmed = basis_net(); dev = w.device
    acc = torch.zeros(w.shape, dtype=torch.float64, device=dev)
    for r in rows:
        acc.add_(tied_gradient(net, w, r).double())
    acc.div_(64)
    eig, vec = torch.linalg.eigh(acc.T @ acc); idx = eig.argsort(descending=True)[:8]; top = eig[idx]; assert bool((top > 0).all())
    right = orient(vec[:, idx]); q = (acc @ right / top.sqrt()[None]).float().contiguous(); r4 = right[:, :4].float().contiguous()
    assert max(ortho_error(q), ortho_error(r4)) < 1e-5
    (OUT / 'WT').mkdir(exist_ok=False)
    torch.save(q.cpu(), OUT / 'WT/public_left_q8.pt'); torch.save(r4.cpu(), OUT / 'WT/public_right_r4.pt')
    norms = [float((q.double().T @ tied_gradient(net, w, rec).double() @ r4.double()).norm()) for rec in pubmed]
    q90 = float(torch.quantile(torch.tensor(norms, dtype=torch.float64), .9, interpolation='linear'))
    g19 = ROOT / '../dpgrape_g19_qwen_claude_20261210/data/PMC/geometry'
    pq = torch.load(g19 / 'public_left_q8.pt', weights_only=True).to(dev).double(); pr = torch.load(g19 / 'public_right_r4.pt', weights_only=True).to(dev).double()
    angle = lambda a, b: float(torch.rad2deg(torch.acos(torch.linalg.svdvals(a.double().T @ b).clamp(max=1).min())))
    res = read_json(SCALES); assert 'WT' not in res
    res['WT'] = dict(q90=q90, scale=.1 * PRIVACY['PMC']['C'] / q90)
    tmp = SCALES.with_suffix('.tmp'); dump(tmp, res); os.replace(tmp, SCALES)   # atomic: the running queue reads this file
    dump(OUT / 'WT/metadata.json', dict(model='qwen2.5-0.5b', direction_records='WikiText-2 public_basis (64, from G7, re-tokenized)',
                                       scale_records='PubMed public_basis (64)', top_eigenvalues=top.tolist(), q90=q90, scale=res['WT']['scale'],
                                       max_principal_angle_deg_vs_pubmed=dict(Q8=angle(q, pq), R4=angle(r4, pr))))
    print('WT q90', q90, 'scale', res['WT']['scale'], 'max principal angle vs PubMed Q8 / R4', angle(q, pq), angle(r4, pr), flush=True)


if __name__ == '__main__':
    dict(data=data, geometry=geometry)[sys.argv[1]]()
