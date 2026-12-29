"""Round 1 (lr1 + H32) config rows. One builder for tests and the experiment so both use identical settings.

Vocabulary settings are fixed a priori (no new selection in this round):
  SST-2 / MNLI H32: the phase-25 public selection locks (copied templates in records/phase25_H32_templates/).
  PubMed H32: the paper's formal H32 row (phase 22: core LR 5e-4 = C2, tail LR 3.16e-3 = V2, tail scale 0.02084).
P multipliers are fixed a priori: SST-2 x1, MNLI x4 (C4 public_select choice), PubMed x1 (primary; x4 report only).
"""
import copy,json
from settings import ROOT
TEMPL=ROOT/'records/phase25_H32_templates'
PM_SELECT_REF='records/phase25_H32_templates/phase22_PM_H32_formal_source.json (P22_PM_RB_H32_formal_V2, selection_phase17_B_S)'
def _f_cls(task):return json.load(open(ROOT/f'results/runs/G1_core_{task}_none_S1000_R13/config.json'))
def _h32_cls(task):return json.load(open(TEMPL/f'P25_main_{task}_H32_S1000_R13.config.json'))
def _pm(method):
 r=copy.deepcopy(_f_cls('SST2'))
 r.update(task='PM',N=1024,q=0.25,divisor=256,C=0.5,delta=1e-05,sigma=5.692702765576543,epsilon_upper=2.989971441128281,
          accounting_receipt_path='records/source_accounting_PM.json',learning_rate=0.0005,tail_learning_rate=None,tail_scale=None,
          geometry_dir='data/geometry/roberta-base',geometry_metadata_sha256='91215308aae80966c996be47f2a31dfa5606e8b92d4c858cb8a60930bd0a7884',
          geometry_files={'public_left_q8.pt':'5a58bddca3eb0aab77f7f2781f69e0a29f5d1c22d070a096af9e36730a6bc8e5','public_right_r4.pt':'b41fb7a02676ac731de56d1364dd387bb4924083987b22134adc826af125001a','metadata.json':'91215308aae80966c996be47f2a31dfa5606e8b92d4c858cb8a60930bd0a7884'},
          steps=256,planned_horizon=256,evaluation_steps=[128,256],evaluation_splits=['public_select'],method='F',variant='F',candidate=None,selection_ref=None,selection_sha256=None)
 if method=='H32':r.update(method='H32',variant='H32',tail_learning_rate=0.00316227766,tail_scale=0.020838516634648047,candidate='V2',selection_ref=PM_SELECT_REF)
 return r
def row(task,method,core_extra,p_mult,seed,run_id,stage='goal_R1',purpose='matrix'):
 assert method in ('F','H32') and core_extra in ('none','lr1')
 if task=='PM':r=_pm(method)
 else:
  r=copy.deepcopy(_h32_cls(task) if method=='H32' else _f_cls(task));r.update(evaluation_steps=[300,1000],evaluation_splits=['public_select','explore_dev'])
 core='lr1' if core_extra=='lr1' else 'old'
 arm=f'{method}_{core}'+(f'_p{int(p_mult)}' if core_extra=='lr1' else '')
 r.update(phase='goal_claude_R1',unit='R1',run_id=run_id,seed=seed,stage=stage,purpose=purpose,scope='goal_claude_gpu0123_public',
          core_extra=core_extra,logical_arm=arm,actual_variant=arm,public_data_only=True,train_split='public_train')
 if core_extra=='lr1':r['p_lr_multiplier']=float(p_mult)
 else:r.pop('p_lr_multiplier',None)
 r.pop('p_normalize',None)
 return r
