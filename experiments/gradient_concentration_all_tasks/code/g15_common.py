"""G15 (2026-12-04, Claude; notes/G15_Figure2扩展_四数据集梯度集中性测量_20261204.md): shared paths, task protocols, data access.
Public data only: every reader goes through public(), which accepts public_basis / public_select and nothing else."""
import json, os
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
ROOT = Path(__file__).resolve().parents[1]
DG = Path('/home/ly/projects/DP-GRAPE')
P23 = DG / 'dpgrape_multimodel_phase23_lr_sensitivity_direction_ext_4090_20261028'
G7E = DG / 'dpgrape_g7_claude_20261112/engine'
G10T = DG / 'dpgrape_g10_domain_train60_20261113'
G11 = DG / 'dpgrape_g11_obs_causal_claude_20261125'
G14 = DG / 'dpgrape_g14_gpt2_table1_claude_20261203'
P18 = DG / 'dpgrape_gpt2_phase18_generation_4090_20261025'
MODEL_PATH = {'roberta-base': P23 / 'vendor/pretrained_model', 'roberta-large': P23 / 'materials/models/roberta-large',
              'bert-base-uncased': P23 / 'materials/models/bert-base-uncased', 'gpt2': P18 / 'materials/models/gpt2',
              'qwen2.5-1.5b': G11 / 'materials/models/qwen2.5-1.5b'}
MODELS = tuple(MODEL_PATH)
CAUSAL = ('gpt2', 'qwen2.5-1.5b')
TASKS = ('PM', 'TGPP', 'SST2', 'MNLI')
Q_CLS = 0.01599875009764862
# (C, sigma, expected batch q*N) at epsilon = 3; tau = sigma * C / (q * N). Sources in the G15 doc section 3.
PROTOCOL = {'PM': (0.5, 5.692702765576543, 0.25 * 1024), 'TGPP': (0.5, 5.692702765576543, 0.25 * 1024),
            'SST2': (0.5, 0.8314595889193571, Q_CLS * 64005), 'MNLI': (10.0, 1.1634100443487945, Q_CLS * 388716)}
SPLITS = ('public_basis', 'public_select')


def public(task, model, split):
    assert split in SPLITS, split   # data isolation: public splits only
    return json.loads((ROOT / 'data' / task / model / f'{split}.json').read_text())


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1))
