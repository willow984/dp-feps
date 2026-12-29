"""Offline verification/recomputation. Python standard library ONLY; no model/GPU.

Usage: python3 -E -S code/recompute_phase15.py --root . [--preparation]
"""
import argparse,csv,hashlib,json,math,statistics,time
from pathlib import Path
from phase15_spec import *

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def raw_metrics(path,identities=None):
 slots={'all':range(19),'field':(0,5,10,15),'ordinary':tuple(i for i in range(19) if i not in (0,5,10,15))}
 totals={k:dict(loss=0.,correct=0,tokens=0,documents=0) for k in slots};ids=[]
 for line in Path(path).read_text().splitlines():
  r=json.loads(line);ids.append(r['id'])
  if len(r['targets'])!=19 or len(r['predictions'])!=19 or len(r['token_losses'])!=19 or any(not math.isfinite(x) or x<0 for x in r['token_losses']):raise RuntimeError('Malformed raw endpoint')
  if identities is not None and identities.get(r['id'])!=hashlib.sha256(json.dumps(r['targets'],separators=(',',':')).encode()).hexdigest():raise RuntimeError('Raw endpoint ID/target identity changed')
  for k,indices in slots.items():
   t=totals[k];loss=sum(r['token_losses'][i] for i in indices);correct=sum(r['targets'][i]==r['predictions'][i] for i in indices)
   if r['metrics'][k]['correct_tokens']!=correct or not math.isclose(r['metrics'][k]['loss_sum'],loss,rel_tol=0,abs_tol=1e-11):raise RuntimeError('Raw per-record metrics changed')
   t['loss']+=loss;t['correct']+=correct;t['tokens']+=len(indices);t['documents']+=1
 if len(ids)!=len(set(ids)) or not ids or (identities is not None and set(ids)!=set(identities)):raise RuntimeError('Missing/duplicate endpoint records')
 return {k:dict(document_mean_loss=t['loss']/t['tokens'],token_weighted_loss=t['loss']/t['tokens'],token_accuracy=t['correct']/t['tokens'],documents=t['documents'],masked_tokens=t['tokens'],correct_tokens=t['correct']) for k,t in totals.items()}
def match_metrics(a,b):
 for group in ('all','field','ordinary'):
  for key,v in a[group].items():
   if isinstance(v,float):
    if not math.isclose(v,b[group][key],rel_tol=0,abs_tol=1e-11):raise RuntimeError('Recomputed endpoint mismatch '+group+'/'+key)
   elif v!=b[group][key]:raise RuntimeError('Recomputed endpoint count mismatch')
def audit_run(root,directory,require_checkpoint=False):
 root=Path(root);d=Path(directory);c=read(d/'config.json');m=read(d/'metadata.json');v=read(d/'metrics.json');curves=read(d/'curve.json')
 for k in ('run_id','unit','model_name','method','stage','search_stage','seed','candidate','core_candidate','tail_candidate','schedule','sigma'):
  if c[k]!=m[k] or c[k]!=v[k]:raise RuntimeError('Run identity changed '+k)
 if c['phase']!=15 or c['steps']!=256 or c['check_only'] or c['method'] not in METHODS or c['unit'] not in UNITS or c['seed'] not in SEEDS:raise RuntimeError('Not a declared full run')
 if c['stage']=='public' and c['seed']!=13:raise RuntimeError('Public seed')
 for k,value in dict(status='complete',completed_updates=256,requested_updates=256,accountant_events=256,N=1024,q=.25,C=.5,divisor=256,sigma=SIGMA,secure_randomness=True,from_original_pretrained=True,checkpoint_resumption_supported=False).items():
  if m.get(k)!=value:raise RuntimeError('Incomplete/changed run '+k)
 if [x['step'] for x in curves]!=[256] or v['final_evaluation']!=curves[-1] or v['steps']!=256:raise RuntimeError('Only final256 endpoint is admissible')
 split='public_select' if c['stage']=='public' else 'confirmation';train='public_train' if c['stage']=='public' else 'private_train'
 if c['train_split']!=train or c['evaluation_split']!=split or m['confirmation_evaluated']!=(c['stage']=='formal'):raise RuntimeError('Data routing mismatch')
 if c['evaluation_split']!=m['evaluation_split'] or c['train_split']!=m['train_split']:raise RuntimeError('Metadata routing mismatch')
 identity=read(root/'records/evaluation_identities_phase15.json')[c['unit']][split]
 recomputed=raw_metrics(d/'evaluation_step_0256.jsonl',identity);match_metrics(recomputed,curves[-1]['metrics'])
 core,tail,total=coordinates(c['unit'],c['method'])
 if (m['core_coordinates'],m['tail_coordinates'],m['total_coordinates'])!=(core,tail,total):raise RuntimeError('Coordinate inventory changed')
 events=[json.loads(line) for line in (d/'events.jsonl').read_text().splitlines()]
 if len(events)!=512:raise RuntimeError('Event count')
 for step in range(1,257):
  e,a=events[2*(step-1):2*step]
  for key,value in dict(event='protected_update',step=step,optimizer_step=step,lr_logical_step=step,gaussian_events=1,divisor=256,
   learning_rate=core_rate(c,step),tail_learning_rate=tail_rate(c,step),noise_core=SIGMA*.5,
   protected_coordinates=total,projection_refreshed=c['method'].startswith('G-') and step in (101,201)).items():
   if e.get(key)!=value:raise RuntimeError('Protected event contract '+key)
  if tail and e['noise_tail']!=SIGMA*.5:raise RuntimeError('Tail noise')
  if grouped(c['method']) and (e['tail_optimizer_step']!=step or not math.isclose(e['core_clip_C']**2+e['tail_clip_C']**2,.25,abs_tol=1e-15)):raise RuntimeError('Grouped mechanism')
  for key,value in dict(event='accountant_commit',step=step,q=.25,sigma=SIGMA,calibrated_horizon=256,accounting_receipt_sha256=c['accounting_receipt_sha256'],public_only=c['stage']=='public').items():
   if a.get(key)!=value:raise RuntimeError('Accounting event contract '+key)
 if m['current_learning_rate']!=core_rate(c,256) or m['current_tail_learning_rate']!=tail_rate(c,256):raise RuntimeError('Final rates')
 frozen=read(d/'frozen_hashes.json')
 if frozen['status']!='passed' or frozen['before']!=frozen['after']:raise RuntimeError('Frozen parameters/buffers')
 if v['checkpoint_sha256']!=m['checkpoint_sha256'] or (require_checkpoint and sha(d/'final.pt')!=m['checkpoint_sha256']):raise RuntimeError('Checkpoint changed')
 for ref in c['selection_refs']:
  p=root/ref['path'];s=read(p)
  if sha(p)!=ref['sha256'] or s['created_unix']>m['started_unix']:raise RuntimeError('Selection lock after job start/changed')
 files={p.name:sha(p) for p in d.iterdir() if p.is_file() and p.suffix!='.pt'}
 return dict(unit=c['unit'],model_name=c['model_name'],method=c['method'],candidate=c['candidate'],core_candidate=c['core_candidate'],tail_candidate=c['tail_candidate'],
  seed=c['seed'],run_id=c['run_id'],stage=c['stage'],search_stage=c['search_stage'],steps=256,loss=recomputed['all']['document_mean_loss'],accuracy=recomputed['all']['token_accuracy'],
  core_lr_first=core_rate(c,1),core_lr_last=core_rate(c,256),tail_lr_first=tail_rate(c,1),tail_lr_last=tail_rate(c,256),
  training_minutes=v['training_seconds']/60,loading_minutes=v['model_loading_seconds']/60,evaluation_minutes=v['evaluation_seconds']/60,saving_minutes=v['saving_seconds']/60,
  wall_minutes=v['total_seconds']/60,peak_allocated_gib=v['peak_allocated_gib'],peak_reserved_gib=v['peak_reserved_gib'],
  total_coordinates=total,tail_coordinates=tail,per_record_raw_gradient_bytes_FP32=v['per_record_raw_gradient_bytes_FP32'],per_record_projected_query_bytes_FP32=v['per_record_projected_query_bytes_FP32'],
  checkpoint_sha256=m['checkpoint_sha256'],started_unix=m['started_unix'],finished_unix=m['finished_unix'],output=str(d.relative_to(root)),files=files,
  accuracy_field=recomputed['field']['token_accuracy'],loss_field=recomputed['field']['document_mean_loss'],accuracy_ordinary=recomputed['ordinary']['token_accuracy'],loss_ordinary=recomputed['ordinary']['document_mean_loss'])
def summaries(rows):
 groups=[]
 for unit,method in sorted({(r['unit'],r['method']) for r in rows}):
  rr=[r for r in rows if r['unit']==unit and r['method']==method]
  if len(rr)!=3 or {r['seed'] for r in rr}!=set(SEEDS):raise RuntimeError('Group must contain exactly three predefined repeats')
  group=dict(unit=unit,method=method,n=3)
  for k in ('accuracy','loss','training_minutes','peak_allocated_gib','peak_reserved_gib'):
   values=[r[k] for r in rr];group[k+'_mean']=statistics.mean(values);group[k+'_sample_sd']=statistics.stdev(values)
  groups.append(group)
 return groups
def differences(rows,groups):
 out=[];g={(r['unit'],r['method']):r for r in groups};rs={(r['unit'],r['method'],r['seed']):r for r in rows}
 for unit in UNITS:
  for label,component,control in [('P1','G-H32','G-Ew'),('P2','L-H32','L-F'),('S1a','G-H32','G-F'),('S1b','L-Ew','L-F'),('S2','L-H32','L-Ew')]:
   a,b=g[unit,component],g[unit,control];r=dict(unit=unit,comparison=label,component=component,control=control,
    accuracy_difference_pp=100*(a['accuracy_mean']-b['accuracy_mean']),loss_difference=a['loss_mean']-b['loss_mean'],
    training_time_change_percent=100*(a['training_minutes_mean']/b['training_minutes_mean']-1),allocated_change_percent=100*(a['peak_allocated_gib_mean']/b['peak_allocated_gib_mean']-1),
    paired_randomness=False,statistical_significance_claimed=False)
   for seed in SEEDS:
    x,y=rs[unit,component,seed],rs[unit,control,seed];r['accuracy_difference_pp_R'+str(seed)]=100*(x['accuracy']-y['accuracy']);r['loss_difference_R'+str(seed)]=x['loss']-y['loss']
   out.append(r)
 return out
def write_csv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('');return
 keys=[k for k in rows[0] if k!='files']
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
def verify_selections(root,public,formal):
 locks=[]
 for unit in UNITS:
  for method in S1_METHODS+S2_METHODS:
   p=root/f'results/selection_{unit}_{method}_phase15.json';s=read(p);search='S1' if method in S1_METHODS else 'S2';initial=S1_CANDIDATES if search=='S1' else S2_CANDIDATES
   rr=[r for r in public if r['unit']==unit and r['method']==method];original=[r for r in rr if r['candidate'] in initial];winner=choose(original,search);ext=extension(search,winner)
   if {r['candidate'] for r in original}!=set(initial) or {r['candidate'] for r in rr}!=set(initial)|({ext} if ext else set()):raise RuntimeError('Missing/excess public candidates')
   if s['public_results']!=rr or s['candidate']!=choose(rr,search) or s['extension_candidate']!=ext or s['selection_did_not_access_confirmation'] is not True or s['formal_runs_started']!=0 or s['rule']!=RULE:raise RuntimeError('Selection does not reproduce')
   if max(r['finished_unix'] for r in rr)>s['created_unix']:raise RuntimeError('Premature selection')
   fr=[r for r in formal if r['unit']==unit and (r['method']==method or (method=='G-Ew' and r['method']=='G-F'))]
   if any(r['started_unix']<s['created_unix'] or r['candidate']!=s['candidate'] for r in fr):raise RuntimeError('Formal candidate/start mismatch')
   if search=='S2':
    parent=read(root/f'results/selection_{unit}_{parent_method(method)}_phase15.json')
    if any(r['core_candidate']!=parent['candidate'] for r in rr+fr):raise RuntimeError('Core inheritance')
   locks.append(dict(unit=unit,method=method,candidate=s['candidate'],extension_candidate=ext,boundary_unresolved=s['boundary_unresolved'],sha256=sha(p),created_unix=s['created_unix']))
 return locks
def recompute(root,preparation=False,out=None):
 root=Path(root);out=Path(out) if out else root/'reports/offline_recomputed';out.mkdir(parents=True,exist_ok=True)
 manifest=root/'package_manifest.json'
 if manifest.exists():
  for rel,digest in read(manifest)['files'].items():
   if sha(root/rel)!=digest:raise RuntimeError('Packaged file changed '+rel)
 references=read(root/'records/reuse_sources_phase15.json')['rows'];reused=[]
 for r in references:
  d=root/r['analysis_record_directory']
  for name,digest in r['files'].items():
   if not name.endswith('.pt') and sha(d/name)!=digest:raise RuntimeError('Reference nonweight file changed')
  raw=raw_metrics(d/'evaluation_step_0256.jsonl');match_metrics(raw,r['subgroups']);reused.append({k:r[k] for k in ('unit','method','seed','run_id','loss','accuracy','training_minutes','peak_allocated_gib','peak_reserved_gib','source_directory','checkpoint_sha256')})
 if len(reused)!=30:raise RuntimeError('Reference count')
 write_csv(out/'reference_runs.csv',reused);write_csv(out/'reference_groups.csv',summaries(reused))
 if preparation:
  if list((root/'results/public').glob('*/config.json')) or list((root/'results/formal').glob('*/config.json')):raise RuntimeError('Preparation verification cannot conceal full runs')
  receipt=dict(status='passed',mode='preparation_only',full_runs=0,reference_runs=30,reference_raw_documents=30720,training_results_pending=True)
 else:
  rows=sorted([audit_run(root,p.parent) for stage in ('public','formal') for p in (root/'results'/stage).glob('*/config.json')],key=lambda r:r['run_id'])
  public=[r for r in rows if r['stage']=='public'];formal=[r for r in rows if r['stage']=='formal']
  if not 48<=len(public)<=58 or len(formal)!=36:raise RuntimeError('Fixed84..94 experiment incomplete')
  groups=summaries(formal)
  if len(groups)!=12 or {(r['unit'],r['method']) for r in groups}!={(u,m) for u in UNITS for m in METHODS}:raise RuntimeError('Missing method/model group')
  locks=verify_selections(root,public,formal);diff=differences(formal,groups)
  for name,rr in [('public_candidates',public),('formal_runs',formal),('group_summary',groups),('differences',diff),('resources',rows),('selections',locks)]:write_csv(out/(name+'.csv'),rr)
  result=dict(public=public,formal=formal,groups=groups,differences=diff,selections=locks,reference_groups=summaries(reused),references=reused);put(out/'summary.json',result)
  receipt=dict(status='passed',mode='complete',full_runs=len(rows),public_runs=len(public),formal_runs=36,logical_updates=256*len(rows),accountant_events=256*len(rows),groups=12,comparisons=10,reference_runs=30)
 put(out/'receipt.json',receipt);return receipt
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--preparation',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args();print(json.dumps(recompute(a.root,a.preparation,a.output),ensure_ascii=False))
