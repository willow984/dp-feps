"""Claude 2026-11-23: RoBERTa-large copy of pm_make.py (G9 doc section 23). Base = the published DP-Adam PubMed large formal row (configs/base_dpadam_pm_large_formal.json, unit F, core C1).
Original docstring: rows for DP-Adam + H32 on PubMed. Base = the published DP-Adam PubMed formal row (configs/base_dpadam_pm_formal.json):
core candidate C3 (1e-4, linear to 0.1), same privacy context. Public tail search V0-V3 (seed 13), formal seeds 13, 42, 2026.
  python pm_make.py public | formal <V>"""
import json, sys
from settings import ROOT, read_json
from phase16_spec import CELLS

base = read_json(ROOT / 'configs/base_dpadam_pm_large_formal.json')


def row(stage, tail, seed):
    r = dict(base); rid = f'PM_L_DPADAM_H32_{stage}_{tail}_R{seed}'
    r.update(method='DP-Adam-H32', run_id=rid, stage=stage, search_stage='S2' if stage == 'public' else 'formal', seed=seed, tail_candidate=tail, candidate=f'C1_{tail}',
             tail_scale=CELLS['F']['H32_scale'], expected_tail_coordinates=32, train_split='public_train' if stage == 'public' else 'private_train', evaluation_split='public_select' if stage == 'public' else 'confirmation')
    return r


if __name__ == '__main__':
    rows = [row('public', v, 13) for v in ('V0', 'V1', 'V2', 'V3')] if sys.argv[1] == 'public' else [row('public', v, 13) for v in ('Vlow', 'Vhigh')] if sys.argv[1] == 'extension' else [row('formal', sys.argv[2], s) for s in (13, 42, 2026)]
    d = ROOT / 'configs' / ('large_' + sys.argv[1]); d.mkdir(exist_ok=True)
    for r in rows:
        (d / f'{r["run_id"]}.json').write_text(json.dumps(r, indent=1))
    print([r['run_id'] for r in rows])
