"""Exact finite matrix, sealed inherited cores and final-only public selections."""
import math
from settings import ROOT,read_json,sha
from phase16_spec import *
def accounting_path(task):return ROOT/f'checks/accounting_{task}_phase16.json'
def validate_accounting(task,x):
 for k,v in dict(status='passed',phase=16,task=task,**TASKS[task],logical_updates=TASKS[task]['steps'],delta=1e-5,sigma_changed=False,mass_guards_unchanged=True,normalized_mass=False).items():
  if x.get(k)!=v:raise RuntimeError('Accounting context '+task+'/'+k)
 upper=max(x[b]['epsilon_upper'] for b in ('coarse','fine','prv'))
 if upper!=x['verified_epsilon_upper'] or upper>TASKS[task]['epsilon_upper']:raise RuntimeError('Fixed historical epsilon bound')
 for b in ('coarse','fine'):
  if x[b]['sampling_probability']!=TASKS[task]['q'] or x[b]['logical_updates']!=TASKS[task]['steps']:raise RuntimeError('PLD task identity')
 return x
def selection_path(unit,method):return ROOT/f'results/selection_{unit}_{method}_phase16.json'
def decision_path(unit,method):return ROOT/f'results/extension_decision_{unit}_{method}_phase16.json'
def inherited_ref(unit,method):
 owner=parent_method(method);old=original_method(owner);p=ROOT/f'records/inherited_selection_{unit}_{old}.json';x=read_json(p)
 if x['winners'][old]!=CELLS[unit]['G' if owner=='G-Ew' else 'L']:raise RuntimeError('Historical core winner changed')
 return dict(path=str(p.relative_to(ROOT)),sha256=sha(p))
def validate_selection(s):
 if s['phase']!=16 or s['status']!='locked' or s['rule']!=RULE or s['selection_did_not_access_confirmation'] is not True or s['formal_runs_started']!=0:raise RuntimeError('Selection seal contract')
 search='S1' if s['method']=='DP-Adam' else 'S2';initial=S1_CANDIDATES if search=='S1' else S2_CANDIDATES
 rr=s['public_results'];first=[r for r in rr if r['candidate'] in initial]
 if {r['candidate'] for r in first}!=set(initial):raise RuntimeError('Missing initial candidate')
 ext=extension(search,choose(first,search));expected=set(initial)|({ext} if ext else set())
 if len(rr)!=len(expected) or {r['candidate'] for r in rr}!=expected or s['candidate']!=choose(rr,search) or s['extension_candidate']!=ext:raise RuntimeError('One-extension selection mismatch')
 if any(r['unit']!=s['unit'] or r['method']!=s['method'] for r in rr):raise RuntimeError('Mixed selection group')
 return s
def selection_ref(unit,method):
 p=selection_path(unit,method);validate_selection(read_json(p));return dict(path=str(p.relative_to(ROOT)),sha256=sha(p))
def fallback_methods():return read_json(ROOT/'records/reuse_contract_phase16.json')['fallback_methods']
def make_row(unit,method,core_candidate=None,tail_candidate=None,seed=13,stage='public',*,refs=(),decision=None,check=False):
 if unit not in UNITS or stage not in ('public','formal') or seed not in ((13,) if stage=='public' else SEEDS):raise ValueError('Undeclared unit/stage/seed')
 cell=CELLS[unit];task=cell['task'];ctx=TASKS[task]
 if not check and (method not in NEW_CLS_METHODS and unit in CLS_UNITS and [unit,method] not in fallback_methods() or unit in PM_UNITS and method!='DP-Adam'):raise ValueError('Method outside fixed matrix')
 if method not in METHODS+('DP-Adam',) or (method=='DP-Adam' and task!='PM'):raise ValueError('Undeclared method/task')
 if unit in CLS_UNITS:
  inherited=CELLS[unit][method[0]]
  if core_candidate is not None and core_candidate!=inherited:raise ValueError('Classification core must inherit historical winner')
  core_candidate=inherited;inherit=inherited_ref(unit,method) if not check else None
 else:inherit=None
 if core_candidate not in S1_FACTORS or grouped(method)!=(tail_candidate in S2_FACTORS):raise ValueError('Candidate/method mismatch')
 if stage=='public' and not check and method not in S2_METHODS+('DP-Adam',):raise ValueError('No new search for inherited baselines/G-F')
 input_context=read_json(ROOT/'records/input_context_phase16.json')['units'][unit];geometry=input_context['geometry_dir'];validate_accounting(task,read_json(accounting_path(task)))
 core,tail,total=coordinates(unit,method);search='S1' if method=='DP-Adam' else 'S2' if grouped(method) else 'inherited'
 tag=method.replace('-','_');candidate=tail_candidate if grouped(method) else core_candidate;short='RL' if cell['model_name']=='roberta-large' else 'RB'
 run_id=f'P16_{unit}_{task}_{short}_{tag}_{search if stage=="public" else "formal"}_{core_candidate}_{tail_candidate or "NA"}_R{seed}'
 if check:run_id=f'P16_CHECK_{unit}_{tag}_R13'
 return dict(phase=16,unit=unit,part='A' if unit in CLS_UNITS else 'B',task=task,model_name=cell['model_name'],method=method,run_id=run_id,stage=stage,search_stage=search if stage=='public' else 'formal',seed=seed,
  candidate=candidate,core_candidate=core_candidate,tail_candidate=tail_candidate,schedule='linear_to_0.1' if core_candidate=='C3' else 'constant',**ctx,delta=1e-5,
  geometry_dir=geometry,geometry_sha256=input_context['geometry_sha256'],Q_sha256=input_context['Q_sha256'],R_sha256=input_context['R_sha256'],tail_scale=input_context['H32_scale_actual'] if method.endswith('H32') else input_context['Ew_scale'] if method=='L-Ew' else None,
  expected_core_coordinates=core,expected_tail_coordinates=tail,expected_total_coordinates=total,accounting_receipt_path=str(accounting_path(task).relative_to(ROOT)),accounting_receipt_sha256=sha(accounting_path(task)),
  train_split='public_train' if stage=='public' else 'private_train',evaluation_split='public_select' if stage=='public' else 'confirmation',auxiliary_split='confirmation_mismatched' if task=='MNLI' and stage=='formal' and not check else None,
  from_original_pretrained=True,checkpoint_resumption_supported=False,check_only=check,historical_inheritance_ref=inherit,selection_refs=list(refs),extension_decision_ref=decision,
  fallback_retrain=not check and unit in CLS_UNITS and method in ('G-Ew','L-F'),joint_gaussian_events_per_update=1,noise_allocation='isotropic_sigma_C_every_active_coordinate',
  core_rank=16 if method.startswith('G-') else 8 if method.startswith('L-') else None,projection_refresh_every=100 if method.startswith('G-') else 0,
  lora_alpha=16 if method.startswith('L-') else None,lora_dropout=0.,adam_betas=[.9**4,.999**4],adam_epsilon=1e-8,weight_decay=0.,actual_memory_cap_gib=24,
  automatic_retry=False,automatic_time_stop=False,loss_name='full_vocabulary_MLM19_mean' if task=='PM' else 'conditional_label_token_CE',dropout_seed_rule='seed*10**9+(step*4+1)*1024+record_index')
def validate_row(row):
 x=make_row(row['unit'],row['method'],row['core_candidate'],row['tail_candidate'],row['seed'],row['stage'],refs=row['selection_refs'],decision=row['extension_decision_ref'],check=row['check_only'])
 if row!=x:raise RuntimeError('Fixed job identity changed')
 validate_context(row)
 if row['historical_inheritance_ref']:
  r=row['historical_inheritance_ref']
  if sha(ROOT/r['path'])!=r['sha256']:raise RuntimeError('Historical selection changed')
 for r in row['selection_refs']:
  if sha(ROOT/r['path'])!=r['sha256']:raise RuntimeError('Public seal changed')
  validate_selection(read_json(ROOT/r['path']))
 if row['extension_decision_ref']:
  r=row['extension_decision_ref'];d=read_json(ROOT/r['path'])
  if sha(ROOT/r['path'])!=r['sha256'] or d['extension_candidate']!=row['candidate'] or (d['unit'],d['method'])!=(row['unit'],row['method']):raise RuntimeError('Wrong boundary extension')
 if not row['check_only'] and row['stage']=='formal' and row['method'] in S2_METHODS+('DP-Adam',):
  s=read_json(selection_path(row['unit'],row['method']))
  if s['candidate']!=row['candidate'] or selection_ref(row['unit'],row['method']) not in row['selection_refs']:raise RuntimeError('Formal choice not sealed')
 return row
def make_jobs():
 rows=[make_row(u,m,tail_candidate=v) for u in CLS_UNITS for m in S2_METHODS for v in S2_CANDIDATES]
 rows += [make_row(u,'DP-Adam',c) for u in PM_UNITS for c in S1_CANDIDATES]
 rows += [make_row(u,'G-F',seed=s,stage='formal') for u in CLS_UNITS for s in SEEDS]
 fb=fallback_methods()
 if len({tuple(x) for x in fb})!=len(fb) or any(u not in CLS_UNITS or m not in ('G-Ew','L-F') for u,m in fb):raise RuntimeError('Undeclared fallback')
 rows += [make_row(u,m,seed=s,stage='formal') for u,m in fb for s in SEEDS]
 return dict(phase=16,initial_jobs=rows,nominal_full_runs=114+3*len(fb),public_runs=60,formal_runs=54+3*len(fb),nominal_updates=100608+3000*len(fb),
  max_extensions=14,max_full_runs=128+3*len(fb),max_updates=113120+3000*len(fb),fallback_methods=fb,
  priority=['G-H32','L-H32','G-F','DP-Adam','L-Ew'],L_Ew_waits_until_all_primary_groups_complete=True,
  selection_rule=RULE,automatic_retry=False,automatic_time_stop=False,automatic_next_phase=False)
def validate_jobs(x):
 if x!=make_jobs():raise RuntimeError('Fixed phase16 matrix changed')
 return x
def get_job(stage,run_id,allow_check=False):
 if run_id.startswith('P16_CHECK_'):
  if not allow_check or stage!='public':raise ValueError('Short checks are public-only')
  rows=[make_row(u,m,'C0' if u in PM_UNITS else None,'V1' if grouped(m) else None,check=True) for u in UNITS for m in (METHODS if u in CLS_UNITS else ('DP-Adam',))]
 else:
  rows=validate_jobs(read_json(ROOT/'configs/jobs_phase16.json'))['initial_jobs'];p=ROOT/'results/resolved_jobs'/(run_id+'.json')
  if p.exists():rows=rows+[read_json(p)]
 found=[r for r in rows if r['run_id']==run_id and r['stage']==stage]
 if len(found)!=1:raise ValueError('Missing unique declared phase16 job')
 return validate_row(found[0])
