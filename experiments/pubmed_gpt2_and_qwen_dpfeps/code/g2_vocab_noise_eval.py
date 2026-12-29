"""CPU diagnostic (Claude, 2026-12-14): how much do the GPT-2 PubMed DP-FEPS vocab coefficients A help or hurt?
Reloads each trained run's small parameters (biases, D, P, A) and scores public_select (public split) with A replaced by:
  trained / seed-mean A (noise averaged out) / column 0 of the seed-mean / zero.  Read-only on the G14 directory."""
import glob, json, sys
import torch
G14 = '/home/ly/projects/DP-GRAPE/dpgrape_g14_gpt2_table1_claude_20261203'
sys.path.insert(0, G14 + '/code')
import g14_model as gm
import g14_common as gc
from g14_dp import evaluate
from transformers import GPT2LMHeadModel

torch.set_num_threads(32)


def cpu_model():
    net = GPT2LMHeadModel.from_pretrained(str(gc.MODEL), local_files_only=True, torch_dtype=torch.float32, attn_implementation='eager')
    for p in net.parameters():
        p.requires_grad_(False)
    return net


gm.load_model = cpu_model
eps = int(sys.argv[1])
runs = sorted(glob.glob(f'{G14}/results/G14_PMC_feps_formal_e{eps}_lr0.00025_t3.16228_p1_R*'))
rows = json.load(open(f'{G14}/data/PMC/public_select.json'))
params = {r: torch.load(r + '/small_parameters.pt', map_location='cpu') for r in runs}
mean_A = torch.stack([p['H:A'] for p in params.values()]).mean(0)
col0 = torch.zeros_like(mean_A); col0[:, 0] = mean_A[:, 0]
model = gm.Gpt2DP('feps', 'PMC', json.load(open(runs[0] + '/config.json')))
out = {}
for r, p in params.items():
    seed = r.rsplit('_R', 1)[1]
    for name, A in (('trained', p['H:A']), ('seed_mean', mean_A), ('mean_col0', col0), ('zero', torch.zeros_like(mean_A))):
        model.theta = {k: v.clone().float() for k, v in p.items()}
        model.theta['H:A'] = A.clone().float()
        res = evaluate(model, rows, 16)
        out.setdefault(seed, {})[name] = (100 * res['token_accuracy'], res['document_mean_loss'])
    print(seed, {k: (round(a, 3), round(l, 4)) for k, (a, l) in out[seed].items()}, flush=True)
json.dump(out, open(f'/tmp/claude-1007/s/930417051894/scratchpad/g2_vocab_noise_e{eps}.json', 'w'), indent=1)
