"""CPU diagnostic (Claude, 2026-12-14): how much can the 32 DP-FEPS vocab coefficients gain on PubMed, noise-free, for the
PRETRAINED model (blocks untouched)? Output-side only: logits = h E0^T + ((h R) A^T) Q^T, h = final normed hidden state.
A is fitted by full-batch Adam on public_basis + public_train[:192] and scored on public_select (all public splits).
Also reports the fit restricted to column 0 of A (the rank-1 bias along r1). Read-only on the engine directories."""
import json, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

torch.set_num_threads(32)
ROOTS = dict(gpt2='/home/ly/projects/DP-GRAPE/dpgrape_g14_gpt2_table1_claude_20261203',
             qwen='/home/ly/projects/DP-GRAPE/dpgrape_g19_qwen_claude_20261210')
MODELS = dict(gpt2='materials/models/gpt2', qwen='materials/models/qwen2.5-0.5b')
name = sys.argv[1]; root = ROOTS[name]
net = AutoModelForCausalLM.from_pretrained(f'{root}/{MODELS[name]}', local_files_only=True, torch_dtype=torch.float32).eval()
E0 = net.get_output_embeddings().weight.detach()
assert net.get_input_embeddings().weight.data_ptr() == E0.data_ptr()          # tied
Q = torch.load(f'{root}/data/PMC/geometry/public_left_q8.pt').float(); R = torch.load(f'{root}/data/PMC/geometry/public_right_r4.pt').float()
load = lambda s: json.load(open(f'{root}/data/PMC/{s}.json'))


@torch.no_grad()
def hidden(rows):
    H, Y = [], []
    for i in range(0, len(rows), 16):
        b = rows[i:i + 16]; L = max(len(r['input_ids']) for r in b)
        ids = torch.full((len(b), L), 0, dtype=torch.long); mask = torch.zeros(len(b), L, dtype=torch.long)
        for j, r in enumerate(b):
            ids[j, :len(r['input_ids'])] = torch.tensor(r['input_ids']); mask[j, :len(r['input_ids'])] = 1
        h = net.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
        for j, r in enumerate(b):
            n = len(r['input_ids']); H.append(h[j, :n - 1]); Y.append(ids[j, 1:n])
    return torch.cat(H), torch.cat(Y)


def score(H, Y, A):
    acc = loss = 0.
    with torch.no_grad():
        for i in range(0, len(Y), 4096):
            lg = H[i:i + 4096] @ E0.T + ((H[i:i + 4096] @ R) @ A.T) @ Q.T
            acc += (lg.argmax(1) == Y[i:i + 4096]).sum().item(); loss += F.cross_entropy(lg, Y[i:i + 4096], reduction='sum').item()
    return 100 * acc / len(Y), loss / len(Y)


t0 = time.time()
fit = load('public_basis') + load('public_train')[:192]
Hf, Yf = hidden(fit); Hs, Ys = hidden(load('public_select'))
print(name, 'tokens fit', len(Yf), 'select', len(Ys), f'{time.time() - t0:.0f}s', flush=True)
base = score(Hs, Ys, torch.zeros(8, 4))
out = dict(base=base)
for tag, mask in (('full32', torch.ones(8, 4)), ('col0', torch.zeros(8, 4).index_fill_(1, torch.tensor([0]), 1.))):
    A = torch.zeros(8, 4, requires_grad=True); opt = torch.optim.Adam([A], lr=float(sys.argv[2]))
    for it in range(int(sys.argv[3])):
        opt.zero_grad(); tot = 0.
        for i in range(0, len(Yf), 4096):
            lg = Hf[i:i + 4096] @ E0.T + ((Hf[i:i + 4096] @ R) @ (A * mask).T) @ Q.T
            l = F.cross_entropy(lg, Yf[i:i + 4096], reduction='sum') / len(Yf); l.backward(); tot += l.item()
        opt.step()
        if it % 10 == 9:
            print(tag, it + 1, 'fit CE', round(tot, 4), 'select', [round(x, 4) for x in score(Hs, Ys, (A * mask).detach())], flush=True)
    out[tag] = dict(select=score(Hs, Ys, (A * mask).detach()), A=(A * mask).detach().tolist())
print(name, 'base', [round(x, 4) for x in base], {k: [round(x, 4) for x in v['select']] for k, v in out.items() if k != 'base'}, f'{time.time() - t0:.0f}s')
json.dump(out, open(f'/tmp/claude-1007/s/930417051894/scratchpad/vocab_potential_{name}.json', 'w'), indent=1)
