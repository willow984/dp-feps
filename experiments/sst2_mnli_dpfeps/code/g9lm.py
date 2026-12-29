"""G9 large MNLI (notes/G9_完整训练集上的H32_SST2先行_20261115.md, section 22): H32 complete scheme on RoBERTa-large, full MNLI, eps 3.
Row = the base MNLI H32 row (configs/g9_MNLI_t1/G9_MNLI_H32_eps3_lr0.001_tlr0.001_R2026.json) with the large model, the phase-16 large MNLI
public directions and scale, and the large SST-2 public-data rates (core 1e-3, vocabulary 3.162e-3; user 2026-11-20).
  python g9lm.py make <stage>  -> configs/g9lm_<stage>/ + jobs file; authorization written separately."""
import json, sys
from settings import ROOT, read_json
from g0_rows import geometry_fields

BASE = 'configs/g9_MNLI_t1/G9_MNLI_H32_eps3_lr0.001_tlr0.001_R2026.json'; GEO = 'data/geometry/MNLI/roberta-large'
STAGES = {'e3': [(s,) for s in (13, 42, 2026, 7, 1234)], 'e8': [(s, 8) for s in (13, 42, 2026, 7, 1234)],   # e8: 2026-11-23 (doc section 23)
          'e1': [(s, 1) for s in (13, 42, 2026, 7, 1234)],   # e1: 2026-11-25
          'e1b': [(s, 1) for s in (2026, 7, 1234)]}   # e1b: 2026-11-25 night (own authorization record)
EPS_BASE = {3: BASE, 8: 'configs/g9_MNLI_t1/G9_MNLI_H32_eps8_lr0.001_tlr0.001_R13.json', 1: 'configs/g9_MNLI_t1e/G9_MNLI_H32_eps1_lr0.001_tlr0.001_R13.json'}


def row(seed, eps=3, stage=None):
    r = read_json(ROOT / EPS_BASE[eps]); meta = read_json(ROOT / GEO / 'metadata.json')
    r.update(run_id=f'G9LM_MNLI_H32_eps{eps}_lr0.001_tlr0.00316_R{seed}', model_name='roberta-large', seed=seed, learning_rate=1e-3, tail_learning_rate=3.16227766e-3,
             tail_scale=meta['tail_scales']['H32']['scale'], actual_variant=f'H32_large_mnli_eps{eps}', authorization=f'records/authorization_20261120_G9LM_{stage}.json', **geometry_fields(GEO))
    assert r['method'] == 'H32' and r['core_extra'] == 'lr1' and r['epsilon_target'] == eps
    return r


def make(stage):
    out = ROOT / f'configs/g9lm_{stage}'; out.mkdir(parents=True, exist_ok=False); jobs = []
    for spec in STAGES[stage]:
        r = row(*spec, stage=stage); (out / f"{r['run_id']}.json").write_text(json.dumps(r, indent=1)); jobs.append(r['run_id'])
    (ROOT / f'configs/g9lm_{stage}_jobs.json').write_text(json.dumps(jobs, indent=1)); print(len(jobs), 'jobs')


if __name__ == '__main__':
    make(sys.argv[2])
