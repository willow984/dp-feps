"""Immutable84-job baseline plus <=10 predeclared public boundary extensions."""
from pathlib import Path
import math
from settings import ROOT,read_json,sha
from phase15_spec import *

def accounting_path():return ROOT/'checks/accounting_PM256_phase15.json'
def validate_accounting(receipt):
 for k,v in dict(status='passed',phase=15,task='PM',logical_updates=256,q=.25,divisor=256,N=1024,C=.5,delta=1e-5,
                 sigma=SIGMA,epsilon_target_upper=EPSILON_UPPER,sigma_changed=False,one_joint_gaussian_event_per_update=True).items():
  if receipt.get(k)!=v:raise RuntimeError('Accounting context '+k)
 for branch in ('coarse','fine','prv'):
  for k,v in dict(task='PM',q=.25,sampling_probability=.25,logical_updates=256,divisor=256,N=1024,sigma=SIGMA).items():
   if receipt[branch].get(k)!=v:raise RuntimeError('Accounting branch '+branch+'/'+k)
 upper=max(receipt[k]['epsilon_upper'] for k in ('coarse','fine','prv'))
 if receipt['epsilon_upper']!=upper or not math.isfinite(upper) or upper>EPSILON_UPPER:raise RuntimeError('Accounting bound changed')
 return receipt

def selection_path(unit,method):return ROOT/f'results/selection_{unit}_{method}_phase15.json'
def decision_path(unit,method):return ROOT/f'results/extension_decision_{unit}_{method}_phase15.json'
def selection_ref(unit,method):
 p=selection_path(unit,method);s=read_json(p);validate_selection(s)
 return dict(path=str(p.relative_to(ROOT)),sha256=sha(p))
def validate_selection(s):
 if s['status']!='locked' or s['rule']!=RULE or s['selection_did_not_access_confirmation'] is not True or s['formal_runs_started']!=0:raise RuntimeError('Invalid public selection lock')
 search='S1' if s['method'] in S1_METHODS else 'S2';initial=S1_CANDIDATES if search=='S1' else S2_CANDIDATES
 rr=s['public_results'];original=[r for r in rr if r['candidate'] in initial]
 if {r['candidate'] for r in original}!=set(initial):raise RuntimeError('Missing initial public candidates')
 first=choose(original,search);ext=extension(search,first);expected=set(initial)|({ext} if ext else set())
 if {r['candidate'] for r in rr}!=expected or len(rr)!=len(expected) or s['candidate']!=choose(rr,search) or s['extension_candidate']!=ext:raise RuntimeError('Selection/one-extension contract')
 if any(r['unit']!=s['unit'] or r['method']!=s['method'] for r in rr):raise RuntimeError('Mixed selection group')
 return s

def make_row(unit,method,core_candidate,tail_candidate=None,seed=13,stage='public',search_stage='S1',*,refs=(),decision=None,check=False):
 if unit not in CELLS or method not in METHODS or stage not in ('public','formal') or seed not in ((13,) if stage=='public' else SEEDS):raise ValueError('Undeclared job')
 if core_candidate not in S1_FACTORS:raise ValueError('Unknown core candidate')
 if grouped(method) != (tail_candidate in S2_FACTORS):raise ValueError('Tail candidate/method mismatch')
 if stage=='public' and not check and ((search_stage=='S1' and method not in S1_METHODS) or (search_stage=='S2' and method not in S2_METHODS)):raise ValueError('Unauthorized public group')
 c=CELLS[unit];geo=f'data/geometry/{c["model_name"]}';gm=read_json(ROOT/geo/'metadata.json');validate_accounting(read_json(accounting_path()))
 if gm['tail_scales']['H32']['scale']!=c['H32_scale'] or gm['tail_scales']['Ew']['scale']!=c['Ew_scale']:raise RuntimeError('Public scale changed')
 core,tail,total=coordinates(unit,method);candidate=tail_candidate if grouped(method) else core_candidate
 tag=method.replace('-','_');identity=f'P15_{unit}_PM_{c["short"]}_{tag}_{search_stage if stage=="public" else "formal"}_{core_candidate}_{tail_candidate or "NA"}_R{seed}'
 if check:identity=f'P15_CHECK_{unit}_{tag}_R13'
 return dict(phase=15,unit=unit,task='PM',model_name=c['model_name'],method=method,run_id=identity,
  stage=stage,search_stage=search_stage if stage=='public' else 'formal',seed=seed,candidate=candidate,core_candidate=core_candidate,tail_candidate=tail_candidate,
  schedule='linear_to_0.1' if core_candidate=='C3' else 'constant',steps=256,N=1024,q=.25,divisor=256,C=.5,delta=1e-5,sigma=SIGMA,
  epsilon_upper=EPSILON_UPPER,accounting_receipt_path=str(accounting_path().relative_to(ROOT)),accounting_receipt_sha256=sha(accounting_path()),
  geometry_dir=geo,geometry_sha256=sha(ROOT/geo/'metadata.json'),Q_sha256=c['Q'],R_sha256=c['R'],
  tail_scale=c['H32_scale'] if method.endswith('H32') else c['Ew_scale'] if method=='L-Ew' else None,
  expected_core_coordinates=core,expected_tail_coordinates=tail,expected_total_coordinates=total,
  train_split='public_train' if stage=='public' else 'private_train',evaluation_split='public_select' if stage=='public' else 'confirmation',
  from_original_pretrained=True,checkpoint_resumption_supported=False,check_only=check,selection_refs=list(refs),extension_decision_ref=decision,
  joint_gaussian_events_per_update=1,noise_allocation='isotropic_sigma_C_every_active_coordinate',
  core_rank=16 if method.startswith('G-') else 8,projection_refresh_every=100 if method.startswith('G-') else 0,
  lora_alpha=16 if method.startswith('L-') else None,lora_dropout=0.,adam_betas=[.9**4,.999**4],adam_epsilon=1e-8,weight_decay=0.,
  actual_memory_cap_gib=24,automatic_retry=False,automatic_time_stop=False,loss_name='full_vocabulary_MLM19_mean')

def validate_row(row):
 expected=make_row(row['unit'],row['method'],row['core_candidate'],row['tail_candidate'],row['seed'],row['stage'],row['search_stage'],
                   refs=row['selection_refs'],decision=row['extension_decision_ref'],check=row['check_only'])
 if row!=expected:raise RuntimeError('Fixed job context changed')
 for ref in row['selection_refs']:
  p=ROOT/ref['path']
  if sha(p)!=ref['sha256']:raise RuntimeError('Selection lock changed')
  validate_selection(read_json(p))
 if row['extension_decision_ref']:
  ref=row['extension_decision_ref'];p=ROOT/ref['path']
  if sha(p)!=ref['sha256'] or read_json(p)['extension_candidate']!=row['candidate']:raise RuntimeError('Wrong boundary extension')
 if not row['check_only']:
  if grouped(row['method']):
   s=read_json(selection_path(row['unit'],parent_method(row['method'])))
   if s['candidate']!=row['core_candidate'] or selection_ref(row['unit'],parent_method(row['method'])) not in row['selection_refs']:raise RuntimeError('Inherited core selection mismatch')
  if row['stage']=='formal':
   owner='G-Ew' if row['method']=='G-F' else row['method'];s=read_json(selection_path(row['unit'],owner))
   if s['candidate']!=row['candidate'] or selection_ref(row['unit'],owner) not in row['selection_refs']:raise RuntimeError('Formal candidate not sealed')
 core_rate(row,1);tail_rate(row,256);return row

def make_jobs():
 rows=[make_row(u,m,c) for u in UNITS for c in S1_CANDIDATES for m in S1_METHODS]
 return dict(phase=15,initial_public_S1=rows,nominal_full_runs=84,nominal_public_runs=48,formal_runs=36,
  nominal_updates=21504,max_extensions=10,max_full_runs=94,max_updates=24064,methods=list(METHODS),units=list(UNITS),
  public_S1_candidates=list(S1_CANDIDATES),public_S2_candidates=list(S2_CANDIDATES),seeds=list(SEEDS),
  boundary_rule='One outward extension only per model/search group; never based on formal scores',selection_rule=RULE,
  dependency='both S1 locks -> S2 and G-F formal; all S2 locks -> remaining15 formal per model',
  automatic_retry=False,automatic_time_stop=False,automatic_next_phase=False)
def validate_jobs(plan):
 if plan!=make_jobs():raise RuntimeError('Fixed84+predeclared boundaries matrix changed')
 return plan
def get_job(stage,run_id,allow_check=False):
 if run_id.startswith('P15_CHECK_'):
  if not allow_check or stage!='public':raise ValueError('Checks cannot enter full matrix')
  rows=[make_row(u,m,'C0','V1' if grouped(m) else None,check=True) for u in UNITS for m in METHODS]
 else:
  plan=validate_jobs(read_json(ROOT/'configs/jobs_phase15.json'));rows=plan['initial_public_S1']
  p=ROOT/'results/resolved_jobs'/(run_id+'.json')
  if p.exists():rows=rows+[read_json(p)]
 found=[r for r in rows if r['run_id']==run_id and r['stage']==stage]
 if len(found)!=1:raise ValueError('Missing unique declared job')
 return validate_row(found[0])

