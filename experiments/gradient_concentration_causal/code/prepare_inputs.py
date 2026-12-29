"""G11: inputs for GPT-2 (copied from phase 18) and Qwen2.5-1.5B (same abstracts, same rule: [EOT] + first 127 tokens).
Public splits only (public_basis 64, public_select 256)."""
import json, shutil, sys
from pathlib import Path
from transformers import AutoTokenizer
W = Path(__file__).resolve().parents[1]
P18 = Path('/home/ly/projects/DP-GRAPE/dpgrape_gpt2_phase18_generation_4090_20261025')
sys.path.insert(0, str(P18 / 'materials/pubmed'))
import pubmed_materials as pm
SPLITS = ('public_basis', 'public_select')
TARGETS = 127
texts = pm.load_texts(P18 / 'materials/pubmed')
tok = AutoTokenizer.from_pretrained(str(W / 'materials/models/qwen2.5-1.5b'), local_files_only=True)
eot = tok.convert_tokens_to_ids('<|endoftext|>')
assert eot == 151643, eot
for split in SPLITS:
    src = json.loads((P18 / f'data/PMC/{split}.json').read_text())
    (W / 'data/gpt2').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(P18 / f'data/PMC/{split}.json', W / f'data/gpt2/{split}.json')
    rows = []
    for r in src:
        ids = tok.encode(texts[r['id']]['text'], add_special_tokens=False)[:TARGETS]
        assert len(ids) == TARGETS, (r['id'], len(ids))
        rows.append(dict(task='PMC', id=r['id'], input_ids=[eot] + ids))
    (W / 'data/qwen2.5-1.5b').mkdir(parents=True, exist_ok=True)
    (W / f'data/qwen2.5-1.5b/{split}.json').write_text(json.dumps(rows) + '\n')
    print(split, len(rows), 'records; qwen len', len(rows[0]['input_ids']))
