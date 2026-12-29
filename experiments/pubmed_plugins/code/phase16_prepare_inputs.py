"""Read-only legacy audits, independent nonweight reference copies and task inputs."""
import gc,json,math,shutil,time,statistics,re
from pathlib import Path
import torch
from transformers import AutoTokenizer
from settings import ROOT,read_json,dump,sha
from phase16_spec import CELLS,TASKS,CLS_UNITS,PM_UNITS,SEEDS,CENTERS,S1_FACTORS
from phase16_tasks import relative_data,validate
from phase16_raw import raw_metrics,match_metrics,primary,identity
from prepare_phase12_inputs import MODELS,ANCHORS
import classification,phase16_mnli

P=ROOT.parent
SOURCES={2:P/'dpgrape_multimodel_phase2_4090_20261005',3:P/'dpgrape_multimodel_phase3_4090_20261005_v2',5:P/'dpgrape_multimodel_phase5_4090_20261006',
 6:P/'dpgrape_multimodel_phase6_4090_20261006',8:P/'dpgrape_multimodel_phase8_4090_20261007',9:P/'dpgrape_multimodel_phase9_4090_20261007',
 10:P/'dpgrape_multimodel_phase10_4090_20261008',14:P/'dpgrape_multimodel_phase14_vocab_lora_4090_20261013',15:P/'dpgrape_multimodel_phase15_vocab_plugin_4090_20261023'}
def lock_path(phase):return SOURCES[phase]/f'configs/input_lock_phase{phase}.json'
def run():
 torch.set_num_threads(2);external={};files={};units={};allrows=[];evaluation_ids={};contracts={};cache={}
 target=ROOT/'records/reused_phase16';target.mkdir(exist_ok=False)
 def checked(path,digest=None):
  path=Path(path);value=sha(path)
  if digest is not None and value!=digest:raise RuntimeError('Historical sealed hash changed '+str(path))
  external[str(path)]=value;return value
 def source_lock(phase):
  if phase not in cache:
   p=lock_path(phase);x=read_json(p);checked(p)
   # Relevant sealed files are verified individually below; source15's entire seal was already checked during backup.
   for name in ('baseline_engine.py','dp_lora.py','classification.py','lr_contract.py','mechanism.py','long_engine.py','h32_reference.py'):
    rel='code/'+name;checked(SOURCES[phase]/rel,x['files'][rel])
   if phase in (6,9):checked(SOURCES[phase]/'code/mnli.py',x['files']['code/mnli.py'])
   cache[phase]=x
  return cache[phase]
 for unit,cell in CELLS.items():
  src=SOURCES[cell['source_phase']];lock=source_lock(cell['source_phase']);task=cell['task'];model=cell['model_name'];ctx=TASKS[task]
  modeldir,modelanchor=MODELS[model]
  if sha(ROOT/modeldir/'model.safetensors')!=modelanchor:raise RuntimeError('Pretrained anchor')
  for p in (ROOT/modeldir).iterdir():
   if p.is_file():
    rel=str(p.relative_to(ROOT));files[rel]=sha(p);checked(src/rel,files[rel])
    if lock['files'][rel]!=files[rel]:raise RuntimeError('Model/tokenizer seal')
  tokenizer=AutoTokenizer.from_pretrained(str(ROOT/modeldir),local_files_only=True,use_fast=True)
  sizes=dict(public_basis=64,public_train=ctx['N'],private_train=ctx['N'],public_select=ctx['public_select_size'],confirmation=ctx['confirmation_size'])
  if task=='MNLI':sizes['confirmation_mismatched']=1500
  datasets={};ids={};tokens={};textgroups={};evalident={}
  for split,n in sizes.items():
   rel=relative_data(task,model,split);v=sha(ROOT/rel);checked(src/rel,v)
   if lock['files'][rel]!=v or (task in ANCHORS and split in ANCHORS[task] and v!=ANCHORS[task][split]):raise RuntimeError('Task split anchor '+rel)
   files[rel]=v;rr=read_json(ROOT/rel);datasets[split]=rr;ids[split]=[r['id'] for r in rr]
   if len(rr)!=n or len(set(ids[split]))!=n:raise RuntimeError('Split size/ID')
   for r in rr:
    validate(r,task)
    if task=='PM':
     if len(r['input_ids'])!=128 or len(r['targets'])!=19 or len(r['masked_positions'])!=19:raise RuntimeError('PM target protocol')
    else:
     expected=classification.encode(tokenizer,r['source_text'],r['label'],r['id'],r['source']['split'],r['group_ids']) if task=='SST2' else phase16_mnli.encode(tokenizer,r['premise'],r['hypothesis'],r['semantic_label'],r['id'],r['source']['split'])
     if r!=expected:raise RuntimeError('Historical encoding/template/truncation mismatch '+task+'/'+r['id'])
   tokens[split]={tuple(r['input_ids']) for r in rr};textgroups[split]={v for r in rr for v in r.get('group_ids',[]) if v}
   if split in ('public_select','confirmation','confirmation_mismatched'):evalident[split]={r['id']:identity(r,task) for r in rr}
  for i,s in enumerate(ids):
   for other in list(ids)[i+1:]:
    if set(ids[s])&set(ids[other]) or tokens[s]&tokens[other] or textgroups[s]&textgroups[other]:raise RuntimeError('Cross-split identity/token/group overlap '+unit+'/'+s+'/'+other)
  if task=='MNLI':
   manifest='data/MNLI/manifest.json';mm=read_json(ROOT/manifest)
   if mm['source_revision']!='bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c':raise RuntimeError('MNLI revision')
   if any([sum(r['label']==i for r in datasets[s]) for i in range(3)]!=[512]*3 for s in ('private_train','public_train')):raise RuntimeError('MNLI balanced train')
  else:manifest='data/SST2/manifest.json' if task=='SST2' else 'data/common_manifest.json'
  files[manifest]=sha(ROOT/manifest);checked(src/manifest,files[manifest])
  if lock['files'][manifest]!=files[manifest]:raise RuntimeError('Task manifest seal')
  geo=f'data/geometry/{model}' if task=='PM' else f'data/geometry/{task}/{model}';gm=read_json(ROOT/geo/'metadata.json')
  if gm['tail_scales']['H32']['scale']!=cell['H32_scale'] or gm['public_basis_sha256']!=files[relative_data(task,model,'public_basis')]:raise RuntimeError('Task-specific public geometry')
  for name in ('metadata.json','public_left_q8.pt','public_right_r4.pt'):
   rel=geo+'/'+name;v=sha(ROOT/rel);files[rel]=v;checked(src/rel,v)
   if lock['files'][rel]!=v or (name.endswith('.pt') and gm['basis_files'][name]['sha256']!=v):raise RuntimeError('Q/R/scale seal')
  units[unit]=dict(**cell,context=ctx,geometry_dir=geo,geometry_sha256=files[geo+'/metadata.json'],Q_sha256=files[geo+'/public_left_q8.pt'],R_sha256=files[geo+'/public_right_r4.pt'],
   H32_scale_actual=gm['tail_scales']['H32']['scale'],Ew_scale=gm['tail_scales']['Ew']['scale'],split_ids=ids,split_sizes=sizes,all_splits_disjoint=True,tokenizer_reencoding_equal=True,
   model_sha256=modelanchor,files={rel:d for rel,d in files.items() if rel.startswith(geo+'/') or rel.startswith(relative_data(task,model,'').rsplit('/',1)[0]+'/') or rel.startswith(str(modeldir)+'/')})
  evaluation_ids[unit]=evalident
  print('TASK_INPUTS_VERIFIED',unit,task,model,flush=True)
 def audit_reference(unit,phase,method,role):
  cell=CELLS[unit];task=cell['task'];model=cell['model_name'];ctx=TASKS[task];src=SOURCES[phase];lock=source_lock(phase)
  rows=[]
  for cfg in (src/'results/formal').glob('*/config.json'):
   row=read_json(cfg)
   if (row['task'],row['model_name'],row['method'])==(task,model,method):rows.append((cfg.parent,row))
  if len(rows)!=3 or {r['seed'] for d,r in rows}!=set(SEEDS):raise RuntimeError('Expected3 historical repeats '+unit+'/'+method)
  inherited=None
  for d,row in sorted(rows,key=lambda x:x[1]['seed']):
   meta=read_json(d/'metadata.json');met=read_json(d/'metrics.json');T=ctx['steps']
   for k,v in dict(status='complete',task=task,model_name=model,method=method,stage='formal',completed_updates=T,requested_updates=T,accountant_events=T,
    sigma=ctx['sigma'],q=ctx['q'],N=ctx['N'],C=ctx['C'],divisor=ctx['divisor'],secure_randomness=True,from_original_pretrained=True,train_split='private_train',evaluation_split='confirmation',confirmation_evaluated=True,static_lock_sha256=sha(lock_path(phase))).items():
    if meta.get(k)!=v:raise RuntimeError('Reference identity '+row['run_id']+'/'+k)
   for k,v in ctx.items():
    if k in ('public_select_size','confirmation_size'):continue
    if row.get(k)!=v:raise RuntimeError('Reference configuration '+row['run_id']+'/'+k)
   if meta['run_id']!=row['run_id'] or meta['seed']!=row['seed'] or met['checkpoint_sha256']!=meta['checkpoint_sha256']:raise RuntimeError('Reference identity fields')
   if role=='original_control':
    cand=cell['G' if method=='DP_GRAPE' else 'L']
    if row['candidate']!=cand or row['learning_rate']!=CENTERS['G' if method=='DP_GRAPE' else 'L']:raise RuntimeError('Inherited center/candidate')
    if row['schedule']!=dict(candidate=cand,horizon=T,denominator=T-1,kind='linear_no_warmup' if cand=='C3' else 'constant',multiplier=S1_FACTORS[cand],final_multiplier=.1 if cand=='C3' else S1_FACTORS[cand]):raise RuntimeError('Inherited schedule')
    selections=[p for p in list((src/'records').rglob('*selection*.json'))+list((src/'results').glob('*selection*.json')) if sha(p)==row['selection_lock_sha256']]
    if not selections:raise RuntimeError('Historical selection not found')
    sp=selections[0];sel=read_json(sp);checked(sp)
    if sel['winners'][method]!=cand or sel['created_unix']>meta['started_unix']:raise RuntimeError('Historical selection time/candidate')
    destsel=ROOT/f'records/inherited_selection_{unit}_{method}.json'
    if not destsel.exists():shutil.copy2(sp,destsel)
    inherited=dict(candidate=cand,learning_rate=row['learning_rate'],schedule=row['schedule'],selection_path=str(destsel.relative_to(ROOT)),selection_sha256=sha(destsel),source_selection_path=str(sp),source_phase=phase,source_input_lock_sha256=sha(lock_path(phase)),config_template=row)
   for split in ('private_train','public_basis','public_train','public_select','confirmation')+(('confirmation_mismatched',) if task=='MNLI' else ()):
    rel=relative_data(task,model,split)
    if sha(src/rel)!=files[rel] or lock['files'][rel]!=files[rel]:raise RuntimeError('Reference data incompatibility')
    checked(src/rel)
   curves=read_json(d/'curve.json')
   if [v['step'] for v in curves]!=[T] or met['final_evaluation']!=curves[-1]:raise RuntimeError('Historical final-only endpoint')
   primary_path=d/f'evaluation_step_{T:04d}.jsonl';raw=raw_metrics(primary_path,task,evaluation_ids[unit]['confirmation'],units[unit]['split_ids']['confirmation']);match_metrics(raw,curves[-1]['metrics'],task)
   aux=None
   if task=='MNLI':
    aux=raw_metrics(d/f'auxiliary_mismatched_step_{T:04d}.jsonl',task,evaluation_ids[unit]['confirmation_mismatched'],units[unit]['split_ids']['confirmation_mismatched']);match_metrics(aux,curves[-1]['auxiliary_metrics'],task)
   ev=[json.loads(s) for s in (d/'events.jsonl').read_text().splitlines()]
   if len(ev)!=2*T:raise RuntimeError('Historical event count')
   for step in range(1,T+1):
    e,a=ev[2*(step-1):2*step]
    if e['step']!=step or e['optimizer_step']!=step or e['gaussian_events']!=1 or a['step']!=step or a['event']!='accountant_commit' or a['q']!=ctx['q'] or a['sigma']!=ctx['sigma']:raise RuntimeError('Historical event identity')
    if role=='original_control':
     rate=row['learning_rate']*(.1 if step==T else 1.-.9*(step-1)/(T-1)) if row['candidate']=='C3' else row['learning_rate']*S1_FACTORS[row['candidate']]
     if e['learning_rate']!=rate or e['divisor']!=ctx['divisor'] or e['projection_refreshed']!=(method=='DP_GRAPE' and step>1 and (step-1)%100==0):raise RuntimeError('Historical LR/divisor/refresh')
   cp=d/'final.pt';checked(cp,meta['checkpoint_sha256']);state=torch.load(cp,map_location='cpu',weights_only=True)
   if any(meta.get(k)!=v for k,v in state['identity'].items()) or any(not bool(torch.isfinite(t).all()) for t in state['model'].values() if t.is_floating_point()):raise RuntimeError('Reference checkpoint identity/finiteness')
   del state;gc.collect();dest=target/unit/row['run_id'];dest.mkdir(parents=True,exist_ok=False);hashes={}
   for p in d.iterdir():
    if p.is_file():
     hashes[p.name]=checked(p)
     if p.suffix!='.pt':shutil.copy2(p,dest/p.name)
   loss,acc=primary(raw,task);mm_loss,mm_acc=primary(aux,task) if aux else (None,None)
   rec=dict(unit=unit,task=task,model_name=model,method={'DP_GRAPE':'G-Ew','DP_LORA':'L-F'}.get(method,method),original_method=method,role=role,seed=row['seed'],run_id=row['run_id'],candidate=row['candidate'],steps=T,
    source_phase=phase,source_directory=str(d),source_input_lock_sha256=sha(lock_path(phase)),analysis_record_directory=str(dest.relative_to(ROOT)),files=hashes,checkpoint_sha256=meta['checkpoint_sha256'],checkpoint_identity_verified=True,checkpoint_finite=True,
    loss=loss,accuracy=acc,auxiliary_loss=mm_loss,auxiliary_accuracy=mm_acc,training_minutes=met['training_seconds']/60,peak_allocated_gib=met['peak_allocated_gib'],peak_reserved_gib=met['peak_reserved_gib'],subgroups=raw,auxiliary=aux,config=row)
   allrows.append(rec);print('REFERENCE_VERIFIED',unit,role,row['run_id'],flush=True)
  return inherited
 for u in CLS_UNITS:
  contracts[u]=dict(identity_passed=True,configuration_passed=True,regression_status='pending',projection_status='pending',inherited={})
  for old,new in [('DP_GRAPE','G-Ew'),('DP_LORA','L-F')]:contracts[u]['inherited'][new]=audit_reference(u,CELLS[u]['source_phase'],old,'original_control')
  # All historical first-layer references are retained as background, never used for selection.
  bg={'A':[(3,'H32'),(3,'F'),(3,'Ew'),(14,'VL1'),(14,'VL4')],
      'B':[(5,'H32'),(8,'F'),(8,'Ew'),(14,'VL1'),(14,'VL4')],
      'C':[(6,'H32'),(10,'F'),(10,'Ew')],'D':[(9,'H32'),(10,'F'),(10,'Ew')]}[u]
  for phase,m in bg:audit_reference(u,phase,m,'background_only')
 for u in PM_UNITS:
  for m in ('G-Ew','L-F'):audit_reference(u,15,m,'PM_baseline_comparison')
  audit_reference(u,3 if u=='E' else 2,'H32','PM_H32_comparison')
 # Read paper values only; never import its exporters or write to the paper tree.
 paper=Path('/home/ly/projects/H32_1022/paper/tables/layer3_system.tex');papertext=paper.read_text();checked(paper);paperchecks=[]
 for u in CLS_UNITS:
  heading=('SST-2' if CELLS[u]['task']=='SST2' else 'MNLI-M')+' / '+CELLS[u]['model_name'][0].upper()+CELLS[u]['model_name'][1:]
  # Preserve the paper's capitalization RoBERTa.
  heading=heading.replace('Roberta','RoBERTa');block=papertext.split('\\textit{'+heading+'}',1)[1].split('\\multicolumn',1)[0]
  for method,papername in [('G-Ew','DP-GRAPE'),('L-F','DP-LoRA')]:
   rr=[r for r in allrows if r['unit']==u and r['method']==method and r['role']=='original_control'];line=next(s for s in block.splitlines() if s.startswith(papername+' &'))
   nums=re.findall(r'\$(?:\\mathbf\{)?([0-9.]+)\}?(?:\\pm([0-9.]+))?\$',line)
   expected=[(f'{statistics.mean(r["accuracy"] for r in rr)*100:.3f}',f'{statistics.stdev(r["accuracy"] for r in rr)*100:.3f}'),(f'{statistics.mean(r["loss"] for r in rr):.5f}',f'{statistics.stdev(r["loss"] for r in rr):.5f}')]
   if nums[:2]!=expected:raise RuntimeError('Reused controls differ from displayed paper values '+u+'/'+method+' '+repr((nums,expected)))
   paperchecks.append(dict(unit=u,method=method,status='passed',displayed_values=nums[:2],source=str(paper)))
 dump(ROOT/'records/input_context_phase16.json',dict(status='passed',phase=16,files=files,units=units,created_unix=time.time()))
 dump(ROOT/'records/evaluation_identities_phase16.json',evaluation_ids)
 dump(ROOT/'records/reuse_sources_phase16.json',dict(status='passed',phase=16,rows=allrows,external_files=external))
 dump(ROOT/'records/reuse_contract_phase16.json',dict(status='identities_verified_regressions_pending',units=contracts,fallback_methods=[],paper_checks=paperchecks,
  configuration_conditions=['exact_model_tokenizer_bytes','all_task_splits_targets_templates_truncation','C_q_sigma_T_divisor','inherited_center_candidate_schedule','rank16_refresh100_reset_projected_only','query_value_rank8_alpha16_dropout0_seed20000_plus_seed','shared_vocab_aliases','source_code_hashes'],created_unix=time.time()))
 dump(ROOT/'checks/input_audit_phase16.json',dict(status='passed',original_controls=24,all_reference_runs=len(allrows),paper_original_controls_match=True,checkpoint_finiteness_cpu=True,all_inputs_hash_verified=True,
  exact_tokenizer_reencoding=True,all_split_id_token_group_disjoint=True,full_training_started=False,external_files=len(external),created_unix=time.time()))
 print('ALL_INPUTS_VERIFIED',len(allrows),'reference endpoints;24 original controls',flush=True)
if __name__=='__main__':run()
