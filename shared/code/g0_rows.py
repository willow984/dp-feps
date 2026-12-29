"""G0 row builders for the goal engine (one builder for tests and later G1-G3 configs).

large_row: RoBERTa-large H32 rows. Start from the base R1 row (all goal-engine fields), then take every model-specific
  value from the phase-22 formal H32 large row of paper Table 3 (records/G0_large_templates): core LR, C3 schedule
  (SST-2), vocabulary LR, tail scale and large geometry. DP parameters (N, q, divisor, C, sigma, delta, steps) are
  asserted identical to the base row. Data files are shared with base (byte-identical, same tokenizer).
wt_row: WikiText masked-token rows (F / Ew / H32, roberta-base), PubMed DP parameters, WT geometry and tail scales.
"""
import copy
from settings import ROOT,read_json,sha
from r1_rows import row as r1_row,_pm
LARGE=ROOT/'records/G0_large_templates'
DP_KEYS=('N','q','divisor','C','sigma','delta','epsilon_upper','steps','accounting_receipt_path')
def geometry_fields(geo):
 d=ROOT/geo;return dict(geometry_dir=geo,geometry_metadata_sha256=sha(d/'metadata.json'),geometry_files={p.name:sha(p) for p in sorted(d.iterdir()) if p.is_file()})
def large_template(task):return read_json(LARGE/f'P22_{task}_RL_H32_formal.config.json')
def large_row(task,core_extra,p_mult,seed,run_id,stage='goal_G1',purpose='matrix',tail_learning_rate=None):
 """H32 on roberta-large; core_extra 'none' = paper's H32 (old core), 'lr1' = learnable rank-1 core."""
 r=r1_row(task,'H32',core_extra,p_mult,seed,run_id,stage=stage,purpose=purpose);f=large_template(task)
 for k in DP_KEYS:
  if r[k]!=f[k]:raise RuntimeError(f'DP parameter differs base/large: {k}')
 r.update(model_name='roberta-large',learning_rate=f['learning_rate'],schedule=f['schedule'],tail_learning_rate=f['tail_learning_rate'],
          tail_scale=f['tail_scale'],candidate=f['candidate'],core_candidate=f['core_candidate'],
          selection_ref='records/G0_large_templates/'+f'P22_{task}_RL_H32_formal.config.json'+' (phase-22 formal H32 large, paper Table 3)',
          selection_sha256=sha(LARGE/f'P22_{task}_RL_H32_formal.config.json'),**geometry_fields(f['geometry_dir']))
 if tail_learning_rate is not None:r.update(tail_learning_rate=float(tail_learning_rate),candidate='override')
 r['phase']='goal_claude_G';r['unit']='G';r['scope']='goal_claude_gpu0123_public'
 return r
def wt_row(method,learning_rate,tail_learning_rate,seed,run_id,stage='goal_G1',purpose='matrix',core_extra='none',p_mult=1.):
 """WikiText MLM, roberta-base. method in F / Ew / H32; PubMed DP parameters (records/accounting_WT_G0.json)."""
 assert method in ('F','Ew','H32')
 r=_pm('F');geo=read_json(ROOT/'data/geometry/WT/roberta-base/metadata.json')
 r.update(task='WT',learning_rate=float(learning_rate),accounting_receipt_path='records/source_accounting_PM.json',**geometry_fields('data/geometry/WT/roberta-base'),
          method=method,variant=method,tail_learning_rate=None if method=='F' else float(tail_learning_rate),
          tail_scale=None if method=='F' else geo['tail_scales'][method]['scale'],candidate=None,selection_ref=None,selection_sha256=None,
          phase='goal_claude_G',unit='G',run_id=run_id,seed=seed,stage=stage,purpose=purpose,scope='goal_claude_gpu0123_public',
          core_extra=core_extra,public_data_only=True,train_split='public_train')
 arm=method+('_lr1_p%d'%int(p_mult) if core_extra=='lr1' else '')
 r.update(logical_arm=arm,actual_variant=arm)
 if core_extra=='lr1':r['p_lr_multiplier']=float(p_mult)
 else:r.pop('p_lr_multiplier',None)
 r.pop('p_normalize',None)
 return r
