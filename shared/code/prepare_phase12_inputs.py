"""Audit immutable four-cell input/result provenance, no new model evaluation."""
import json,math,shutil,time,hashlib,gc,csv
from pathlib import Path
import torch
from settings import ROOT,read_json,dump,sha,data
from lr_contract import learning_rate
CELLS={
'A':dict(source='dpgrape_multimodel_phase3_4090_20261005_v2',phase=3,task='PM',model_name='roberta-base',prefix='PM_RB_H32_formal_C2',steps=256,candidate='C2',scale=.020838516634648047,geometry='data/geometry/roberta-base',geometry_sha='91215308aae80966c996be47f2a31dfa5606e8b92d4c858cb8a60930bd0a7884'),
'B':dict(source='dpgrape_multimodel_phase2_4090_20261005',phase=2,task='PM',model_name='roberta-large',prefix='PM_RL_H32_formal_C2',steps=256,candidate='C2',scale=.014947770659489795,geometry='data/geometry/roberta-large',geometry_sha='81525d52497c12738962586ceb5c1db12b30153733b3b8de465527b166904010'),
'C':dict(source='dpgrape_multimodel_phase3_4090_20261005_v2',phase=3,task='SST2',model_name='roberta-base',prefix='SST2_RB_H32_formal_C2',steps=1000,candidate='C2',scale=.001952023912005509,geometry='data/geometry/SST2/roberta-base',geometry_sha='e70c50663cdfa1cca4ccffd735933efbde6175bfe89c577862640ad1824aeac8'),
'D':dict(source='dpgrape_multimodel_phase5_4090_20261006',phase=5,task='SST2',model_name='roberta-large',prefix='SST2_RL_H32_formal_C3',steps=1000,candidate='C3',scale=.002012077161891786,geometry='data/geometry/SST2/roberta-large',geometry_sha='86f054d993bc35a9ec21fdc88f5a7d8160817d5a5a416dcbcf874f92d0022c82')}
ANCHORS={
'PM':dict(private_train='df7cbcf877e88eeaeee9de3c2b79e3e0ca45aece657f7cc2acb3ed289cfa8b0a',confirmation='ddc09ea403cb7fcdae5715b6978bec8144a6ad21553b773b2461bc630af25273',public_basis='9523bd8fc2f2ce1bb007a2d1e528664dc7210a38ce48e2da8b364965b359fc19'),
'SST2':dict(private_train='97b2dff554049822af192d2fead7c30d6399a5d4de5d43f09e6e5182fe71570a',confirmation='e74a8f2a0274d3d757d342bc1cd74e061494860d6f39fea7bd83219eee72e93e',public_basis='acb6383d7389eca173a6a964d5f6510a93e5829f7fbe76ce41bb2350c4dd3528')}
MODELS={'roberta-base':('vendor/pretrained_model','5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81'),'roberta-large':('materials/models/roberta-large','047c85f0b96269cd62e6f732644f067004eebd95af5b5d35965ae2528f13bf38')}

def audit_raw(path,records,task,metrics):
 rows=[json.loads(s) for s in path.read_text().splitlines()]
 if [r['id'] for r in rows]!=[r['id'] for r in records]:raise RuntimeError('Raw evaluation IDs differ')
 if task=='PM':
  from fields import PROTECTED_TARGET_INDICES
  groups=dict(all=list(range(19)),field=list(PROTECTED_TARGET_INDICES),ordinary=[i for i in range(19) if i not in PROTECTED_TARGET_INDICES])
  for r,original in zip(rows,records):
   if r['targets']!=original['targets'] or len(r['predictions'])!=19 or len(r['token_losses'])!=19 or not all(math.isfinite(x) for x in r['token_losses']):raise RuntimeError('Raw PubMed targets/loss')
  for name,indices in groups.items():
   loss=sum(sum(r['token_losses'][i] for i in indices) for r in rows)/(len(rows)*len(indices))
   correct=sum(sum(r['predictions'][i]==r['targets'][i] for i in indices) for r in rows)
   if abs(loss-metrics[name]['document_mean_loss'])>1e-12 or correct/(len(rows)*len(indices))!=metrics[name]['token_accuracy']:raise RuntimeError('PM raw aggregate '+name)
 else:
  for r,original in zip(rows,records):
   if r['label']!=original['label'] or r['verbalizer_ids']!=[6587,372] or r['prediction']!=max(range(2),key=lambda i:r['probabilities'][i]) or not math.isfinite(r['loss']):raise RuntimeError('SST2 raw labels/probabilities')
  if abs(sum(r['loss'] for r in rows)/len(rows)-metrics['all']['loss'])>1e-12 or sum(r['label']==r['prediction'] for r in rows)/len(rows)!=metrics['all']['accuracy']:raise RuntimeError('SST2 raw aggregate')
 return len(rows)

def run():
 target=ROOT/'records/reused_H32_phase12';target.mkdir(parents=True,exist_ok=False)
 external={};checked=set();cells={};all_rows=[]
 for unit,info in CELLS.items():
  source=ROOT.parent/info['source'];phase=info['phase'];lock_path=source/f'configs/input_lock_phase{phase}.json';lock=read_json(lock_path)
  if source not in checked:
   for rel,digest in lock['files'].items():
    if sha(source/rel)!=digest:raise RuntimeError('Prior sealed file changed '+str(source/rel))
   for absolute,digest in {**lock['environment_files'],**lock['external_prior_files']}.items():
    if sha(absolute)!=digest:raise RuntimeError('Prior environment/source changed '+absolute)
   checked.add(source)
  external[str(lock_path)]=sha(lock_path);paths={};datasets={};identities={}
  modeldir,modelsha=MODELS[info['model_name']]
  if sha(ROOT/modeldir/'model.safetensors')!=modelsha:raise RuntimeError('Design model anchor')
  for p in (source/modeldir).iterdir():
   if p.is_file():
    rel=p.relative_to(source).as_posix()
    if sha(ROOT/rel)!=sha(p):raise RuntimeError('Model/tokenizer changed '+rel)
    paths[rel]=sha(p);external[str(p)]=sha(p)
  datadir='data/'+info['model_name'] if info['task']=='PM' else 'data/SST2/'+info['model_name']
  for split,expected_size in [('private_train',1024),('public_train',1024),('public_select',256),('public_basis',64),('confirmation',1024 if info['task']=='PM' else 872)]:
   rel=f'{datadir}/{split}.json';digest=sha(ROOT/rel)
   if digest!=sha(source/rel) or digest!=lock['files'][rel] or (split in ANCHORS[info['task']] and digest!=ANCHORS[info['task']][split]):raise RuntimeError('Design data anchor '+rel)
   records=data(split,info['model_name'],info['task']);datasets[split]=records;ids={r['id'] for r in records}
   if len(records)!=expected_size or len(ids)!=len(records):raise RuntimeError('Data count/ID duplicate')
   if info['task']=='PM' and any(len(r['input_ids'])!=128 or len(r['targets'])!=19 for r in records):raise RuntimeError('PM targets')
   if info['task']=='SST2' and any(r['verbalizer_ids']!=[6587,372] or r['template']!='*cls**sent_0*_It_was*mask*.*sep+*' for r in records):raise RuntimeError('SST2 prompt/labels')
   paths[rel]=digest;external[str(source/rel)]=digest;identities[split]=ids
  for i,split in enumerate(identities):
   for other in list(identities)[i+1:]:
    if identities[split]&identities[other]:raise RuntimeError('Split leakage')
  geom=ROOT/info['geometry'];meta=read_json(geom/'metadata.json')
  if sha(geom/'metadata.json')!=info['geometry_sha'] or meta['tail_scales']['H32']['scale']!=info['scale']:raise RuntimeError('Geometry/scale design anchor')
  for name in ('metadata.json','public_left_q8.pt','public_right_r4.pt'):
   rel=info['geometry']+'/'+name;digest=sha(ROOT/rel)
   if digest!=sha(source/rel) or digest!=lock['files'][rel]:raise RuntimeError('Old geometry changed')
   if name.endswith('.pt') and digest!=meta['basis_files'][name]['sha256']:raise RuntimeError('Geometry internal digest')
   paths[rel]=digest;external[str(source/rel)]=digest
  audit_fn=__import__(f'phase{phase}_results',fromlist=['audit_training']).audit_training
  reused=[]
  for seed in (13,42,2026):
   run_id=info['prefix']+f'_R{seed}';directory=source/'results/formal'/run_id;row=read_json(directory/'config.json');metadata=read_json(directory/'metadata.json');metrics=read_json(directory/'metrics.json')
   for k,v in dict(task=info['task'],model_name=info['model_name'],method='H32',seed=seed,steps=info['steps'],candidate=info['candidate'],tail_scale=info['scale'],geometry_dir=info['geometry'],N=1024,C=.5,delta=1e-5,learning_rate=.002,tail_learning_rate=.00632455532,scale_tail_learning_rate=True,dynamic_inventory=True).items():
    if row.get(k)!=v:raise RuntimeError('Old fixed protocol '+unit+'/'+k)
   reference=audit_fn(source,row,sha(lock_path))
   events=[json.loads(x) for x in (directory/'events.jsonl').read_text().splitlines()]
   for step in range(1,row['steps']+1):
    e=events[2*(step-1)]
    if e['projection_refreshed'] or e['noise_core']!=row['sigma']*.5 or e['noise_tail']!=row['sigma']*.5 or e['tail_learning_rate']!=learning_rate(dict(row,learning_rate=row['tail_learning_rate']),step):raise RuntimeError('Old H32 clock/noise')
   if [x['step'] for x in read_json(directory/'curve.json')]!=[row['steps']]:raise RuntimeError('Old formal not final-only')
   count=audit_raw(directory/f'evaluation_step_{row["steps"]:04d}.jsonl',datasets['confirmation'],info['task'],metrics['final_evaluation']['metrics'])
   state=torch.load(directory/'final.pt',map_location='cpu',weights_only=True)
   if any(metadata.get(k)!=v for k,v in state['identity'].items()):raise RuntimeError('Saved checkpoint identity differs')
   del state;gc.collect()
   found=[]
   for p in list((source/'records').rglob('*selection*.json'))+list((source/'results').glob('*selection*.json')):
    if sha(p)==row['selection_lock_sha256']:found.append(p)
   if not found:raise RuntimeError('Historical selection lock missing')
   for p in found:external[str(p)]=sha(p)
   dest=target/unit/run_id;dest.mkdir(parents=True,exist_ok=False)
   for p in directory.iterdir():
    if p.is_file():
     external[str(p)]=sha(p)
     if p.suffix!='.pt':shutil.copy2(p,dest/p.name)
   record=dict(reference,unit=unit,source='reused',source_phase=phase,source_directory=str(directory),source_input_lock_sha256=sha(lock_path),
    final_checkpoint_path=str(directory/'final.pt'),checkpoint_identity_loaded_on_cpu=True,old_checkpoint_reinference_performed=False,config=row,
    evaluation_documents=count,subgroups=metrics['final_evaluation']['metrics'])
   reused.append(record);all_rows.append(record)
  cells[unit]=dict(**info,files=paths,reused=reused,split_counts={s:len(rr) for s,rr in datasets.items()},all_split_ids_disjoint=True,
   source_input_lock_sha256=sha(lock_path),q_sha256=paths[info['geometry']+'/public_left_q8.pt'],r_sha256=paths[info['geometry']+'/public_right_r4.pt'])
  print('REUSE_CELL_VERIFIED',unit,len(reused),'tail_scale',info['scale'],flush=True)
 if len(all_rows)!=12 or sum(r['steps'] for r in all_rows)!=7536:raise RuntimeError('Historical unique counts')
 dump(ROOT/'records/reuse_sources_phase12.json',dict(status='passed',cells=cells,rows=all_rows,external_files=external,reused_runs=12,reused_updates=7536,
  same_training_behavior_pending_regression=True,resource_dates_differ=True,resource_reuse_only_descriptive=True,extra_H32_runs=0))
 dump(ROOT/'checks/input_audit_phase12.json',dict(status='passed',cells=list(cells),reused_runs=12,reused_updates=7536,old_checkpoint_identities_loaded=12,
  raw_predictions_recomputed=True,checks_status='input and source audit; mechanism/GPU admission separate',private_or_confirmation_model_scoring_performed=False))
 print('INPUTS_AND_12_H32_ENDPOINTS_VERIFIED',flush=True)
if __name__=='__main__':run()
