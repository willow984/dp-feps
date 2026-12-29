"""G9 large (notes/G9_完整训练集上的H32_SST2先行_20261115.md, section 20): H32 complete scheme (lr1 core + 32 vocabulary coefficients) on
RoBERTa-large, full SST-2. Rows = the base G9 row (configs/g9_SST2/G9_SST2_H32_eps3_lr0.002_R13.json) with the large model, the phase-16
large public directions and scale (data/geometry/SST2/roberta-large), sigma of records/accounting_G9_SST2_eps<e>.json; vocabulary rate =
core rate x 3.162 as in G9.  python g9l.py make <stage>  -> configs/g9l_<stage>/ + jobs file; authorization written separately."""
import json, sys
from settings import ROOT, read_json
from g0_rows import geometry_fields

BASE = 'configs/g9_SST2/G9_SST2_H32_eps3_lr0.002_R13.json'; GEO = 'data/geometry/SST2/roberta-large'
STAGES = {'check': [(3, 2e-3, 13)], 'sel': [(3, lr, s) for lr in (5e-4, 1e-3, 2e-3, 4e-3) for s in (13, 42)],
          't1': [(3, 1e-3, s) for s in (2026, 7, 1234)] + [(e, 1e-3, s) for e in (1, 8) for s in (13, 42, 2026, 7, 1234)],
          's10': [(e, 1e-3, s) for e in (1, 3, 8) for s in (11, 23, 101, 314, 777)]}   # 2026-11-20 day: five more seeds (doc section 21)   # Table 1 at the chosen rate 1e-3   # G9 doc section 20, stage 1


def row(eps, lr, seed, stage):
    r = read_json(ROOT / BASE); acc = read_json(ROOT / f'records/accounting_G9_SST2_eps{eps}.json'); meta = read_json(ROOT / GEO / 'metadata.json')
    rid = f'G9L_SST2_H32_eps{eps}_lr{lr:g}_R{seed}'
    r.update(run_id=rid, model_name='roberta-large', seed=seed, sigma=acc['sigma'], epsilon_upper=acc['epsilon_upper'], epsilon_target=eps,
             accounting_receipt_path=f'records/accounting_G9_SST2_eps{eps}.json', learning_rate=lr, tail_learning_rate=lr * 3.16227766,
             tail_scale=meta['tail_scales']['H32']['scale'], actual_variant=f'H32_large_eps{eps}_lr{lr:g}', authorization=f'records/authorization_20261119_G9L_{stage}.json',
             **geometry_fields(GEO))
    assert (r['N'], r['q'], r['delta'], r['steps']) == (acc['N'], acc['q'], acc['delta'], acc['logical_updates']) and r['method'] == 'H32' and r['core_extra'] == 'lr1'
    return r


def make(stage):
    out = ROOT / f'configs/g9l_{stage}'; out.mkdir(parents=True, exist_ok=False); jobs = []
    for spec in STAGES[stage]:
        r = row(*spec, stage); (out / f"{r['run_id']}.json").write_text(json.dumps(r, indent=1)); jobs.append(r['run_id'])
    (ROOT / f'configs/g9l_{stage}_jobs.json').write_text(json.dumps(jobs, indent=1)); print(len(jobs), 'jobs')


if __name__ == '__main__':
    make(sys.argv[2])
