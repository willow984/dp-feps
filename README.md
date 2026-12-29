# DP-FEPS

Source code of the experiments for DP-FEPS, which fine-tunes the token embedding of a
language model under differential privacy with an 8 x 4 coefficient matrix `A`:
`E = E0 + Q A R^T`, where `Q` and `R` come from public gradients. In the code, DP-FEPS is
called `H32` (RoBERTa engines) or `feps` (all other engines).

This repository contains source code only: no data, model weights, checkpoints, run
configurations, or results.

## Layout

```
shared/code/     modules used unchanged by several RoBERTa / GPT-2 engines
experiments/     one folder per engine; each folder is its own project root
third_party/     code this project builds on (see below)
```

| Folder in `experiments/` | Used for |
|---|---|
| `pubmed_baselines`, `pubmed_plugins` | PubMed, RoBERTa: DP-GRAPE, DP-LoRA (first), DP-Adam (second), and DP-FEPS as a plug-in |
| `pubmed_dpfeps` | PubMed, RoBERTa: complete DP-FEPS |
| `pubmed_dpadam_plugin` | PubMed, RoBERTa: DP-Adam + DP-FEPS |
| `sst2_mnli_dpfeps` | SST-2 and MNLI, RoBERTa: complete DP-FEPS |
| `sst2_roberta_base`, `sst2_roberta_base_dpadam_plugin`, `mnli_roberta_base`, `sst2_mnli_roberta_large`, `sst2_roberta_large_dpadam_plugin` | SST-2 and MNLI, RoBERTa: baselines and plug-ins |
| `table1_3gpp`, `plugins_3gpp_and_roberta_large` | 3GPP: RoBERTa and GPT-2 |
| `table1_gpt2`, `plugins_gpt2`, `pubmed_gpt2_and_qwen_dpfeps` | GPT-2 on PubMed, SST-2, MNLI; the last folder also covers Qwen2.5 on PubMed |
| `table1_plugins_qwen` | Qwen2.5-0.5B, all tasks |
| `pubmed_ablations_roberta`, `pubmed_ablations_roberta_large_directions`, `pubmed_ablations_gpt2`, `pubmed_ablations_qwen` | noise, size, direction, and input/output ablations |
| `memory` | peak GPU memory |
| `gradient_concentration_causal`, `gradient_concentration_all_tasks` | gradient energy and alignment measurements |

## Running

Python 3.10; see `requirements.txt`. `torchcsprng` must be built from source for CUDA.

Run a script from its engine folder and put the shared modules on the path:

```
cd experiments/pubmed_dpfeps
PYTHONPATH=../../shared/code python code/goal_train.py --config <config.json>
```

Each engine reads `data/`, `configs/`, `records/`, and `materials/models/` below its own
folder. These are not included. `runtime/python.txt` holds the interpreter that is started
for child processes. Some scripts contain absolute paths of the original server or refer to
sibling folders by their original names; adapt them before use.

## Third-party code

`third_party/runtime_lib/dpgrape` and `third_party/stage3_source` contain code based on the
DP-GRAPE implementation and the libraries it uses. Their original licences apply.
