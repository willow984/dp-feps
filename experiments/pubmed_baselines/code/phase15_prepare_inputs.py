"""Verify fixed input anchors and30 historical reference endpoints; CPU/read-only sources."""
import gc,json,math,shutil,time
from pathlib import Path
import torch
from settings import ROOT,read_json,dump,sha,data
from phase15_spec import CELLS,SEEDS,SIGMA,EPSILON_UPPER
from prepare_phase12_inputs import ANCHORS,MODELS,audit_raw

def run():
 torch.set_num_threads(2);source=ROOT.parent/'dpgrape_multimodel_phase14_vocab_lora_4090_20261013'
 lock=read_json(source/'configs/input_lock_phase14.json');external={};cells={};old=[]
 target=ROOT/'records/reused_phase15';target.mkdir(exist_ok=False)
 for unit,c in CELLS.items():
  identities={};paths={}
  for split,n in [('public_basis',64),('public_train',1024),('public_select',256),('private_train',1024),('confirmation',1024)]:
   rel=f'data/{c["model_name"]}/{split}.json';digest=sha(ROOT/rel)
   if digest!=lock['files'][rel] or digest!=sha(source/rel) or (split in ANCHORS['PM'] and digest!=ANCHORS['PM'][split]):raise RuntimeError('Data anchor '+rel)
   records=data(split,c['model_name'],'PM');ids=[r['id'] for r in records]
   if len(records)!=n or len(set(ids))!=n or any(len(r['input_ids'])!=128 or len(r['targets'])!=19 or len(r['masked_positions'])!=19 for r in records):raise RuntimeError('Record capacity/target protocol')
   identities[split]=ids;paths[rel]=digest
  for i,s in enumerate(identities):
   for other in list(identities)[i+1:]:
    if set(identities[s])&set(identities[other]):raise RuntimeError('Split leakage')
  geometry=f'data/geometry/{c["model_name"]}';meta=read_json(ROOT/geometry/'metadata.json')
  if meta['tail_scales']['H32']['scale']!=c['H32_scale'] or meta['tail_scales']['Ew']['scale']!=c['Ew_scale']:raise RuntimeError('Public scale anchor')
  for name,anchor in [('public_left_q8.pt',c['Q']),('public_right_r4.pt',c['R']),('metadata.json',lock['files'][geometry+'/metadata.json'])]:
   rel=geometry+'/'+name;digest=sha(ROOT/rel)
   if digest!=anchor or digest!=lock['files'][rel] or digest!=sha(source/rel):raise RuntimeError('Geometry hash mismatch '+rel)
   paths[rel]=digest
  modeldir,modelhash=MODELS[c['model_name']]
  if sha(ROOT/modeldir/'model.safetensors')!=modelhash:raise RuntimeError('Original pretrained weights')
  for p in (ROOT/modeldir).iterdir():
   if p.is_file():
    rel=str(p.relative_to(ROOT))
    if sha(p)!=lock['files'][rel]:raise RuntimeError('Model/tokenizer seal '+rel)
    paths[rel]=sha(p)
  cells[unit]=dict(paths=paths,split_ids=identities,split_counts={k:len(v) for k,v in identities.items()},
                    all_split_ids_disjoint=True,model_name=c['model_name'],H32_scale=c['H32_scale'],Ew_scale=c['Ew_scale'])
  sources=[(3 if unit=='A' else 2,ROOT.parent/('dpgrape_multimodel_phase3_4090_20261005_v2' if unit=='A' else 'dpgrape_multimodel_phase2_4090_20261005'),('F','Ew','H32')),
           (11 if unit=='A' else 14,ROOT.parent/('dpgrape_multimodel_phase11_4090_20261009' if unit=='A' else 'dpgrape_multimodel_phase14_vocab_lora_4090_20261013'),('VL1','VL4'))]
  confirmation=data('confirmation',c['model_name'],'PM')
  for phase,src,methods in sources:
   lockpath=src/('configs/input_lock_phase11_v2.json' if phase==11 else f'configs/input_lock_phase{phase}.json')
   external[str(lockpath)]=sha(lockpath)
   for method in methods:
    found=[]
    for p in (src/'results/formal').glob('*/config.json'):
     row=read_json(p)
     if row['task']=='PM' and row['model_name']==c['model_name'] and row['method']==method:found.append((p.parent,row))
    if len(found)!=3 or {r['seed'] for d,r in found}!=set(SEEDS):raise RuntimeError('Historical fixed3 repeats')
    for directory,row in sorted(found,key=lambda x:x[1]['seed']):
     meta=read_json(directory/'metadata.json');metrics=read_json(directory/'metrics.json')
     candidate='C2' if method in ('F','Ew','H32') else ('T3' if method=='VL1' else 'T0') if unit=='A' else 'S3'
     expected=dict(status='complete',stage='formal',task='PM',model_name=c['model_name'],method=method,requested_updates=256,
       completed_updates=256,accountant_events=256,sigma=SIGMA,q=.25,N=1024,C=.5,divisor=256,secure_randomness=True,
       from_original_pretrained=True,train_split='private_train',evaluation_split='confirmation',confirmation_evaluated=True,
       static_lock_sha256=sha(lockpath),candidate=candidate)
     for key,value in expected.items():
      if meta.get(key)!=value:raise RuntimeError('Historical endpoint identity '+row['run_id']+'/'+key)
     if row['candidate']!=candidate or row['seed']!=meta['seed'] or row['run_id']!=meta['run_id']:raise RuntimeError('Historical config')
     source_confirmation=src/f'data/{c["model_name"]}/confirmation.json'
     compatible=sha(source_confirmation)==paths[f'data/{c["model_name"]}/confirmation.json']
     external[str(source_confirmation)]=sha(source_confirmation)
     curves=read_json(directory/'curve.json')
     if [x['step'] for x in curves]!=[256] or metrics['final_evaluation']!=curves[-1]:raise RuntimeError('Historical fixed endpoint')
     audit_raw(directory/'evaluation_step_0256.jsonl',confirmation if compatible else read_json(source_confirmation),'PM',curves[-1]['metrics'])
     events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
     if len(events)!=512:raise RuntimeError('Historical events count')
     for step in range(1,257):
      e,a=events[2*(step-1):2*step]
      if e['step']!=step or e['gaussian_events']!=1 or e['optimizer_step']!=step or a['step']!=step or a['event']!='accountant_commit' or a['q']!=.25 or a['sigma']!=SIGMA:raise RuntimeError('Historical event identity')
     cp=directory/'final.pt'
     if sha(cp)!=meta['checkpoint_sha256'] or sha(cp)!=metrics['checkpoint_sha256']:raise RuntimeError('Historical checkpoint hash')
     state=torch.load(cp,map_location='cpu',weights_only=True)
     if any(meta.get(k)!=v for k,v in state['identity'].items()) or any(not torch.isfinite(t).all() for t in state['model'].values() if t.is_floating_point()):raise RuntimeError('Historical checkpoint identity/nonfinite')
     del state;gc.collect()
     dest=target/unit/row['run_id'];dest.mkdir(parents=True)
     files={}
     for p in directory.iterdir():
      if p.is_file():
       files[p.name]=sha(p);external[str(p)]=files[p.name]
       if p.suffix!='.pt':shutil.copy2(p,dest/p.name)
     values=curves[-1]['metrics']['all']
     old.append(dict(unit=unit,model_name=c['model_name'],method=method,seed=row['seed'],candidate=candidate,
       stage='formal',status='complete',steps=256,run_id=row['run_id'],source_phase=phase,source_directory=str(directory),
       analysis_record_directory=str(dest.relative_to(ROOT)),source_input_lock_sha256=sha(lockpath),files=files,
       checkpoint_sha256=meta['checkpoint_sha256'],checkpoint_identity_verified=True,confirmation_compatible=compatible,
       reference_scope='same_confirmation' if compatible else 'background_only',loss=values['document_mean_loss'],accuracy=values['token_accuracy'],
       training_minutes=metrics['training_seconds']/60,peak_allocated_gib=metrics['peak_allocated_gib'],peak_reserved_gib=metrics['peak_reserved_gib'],
       subgroups=curves[-1]['metrics'],config=row))
     print('REFERENCE_VERIFIED',unit,row['run_id'],'confirmation',compatible,flush=True)
 if len(old)!=30:raise RuntimeError('Historical reference matrix changed')
 dump(ROOT/'records/reuse_sources_phase15.json',dict(status='passed',rows=old,external_files=external,cells=cells,
   reused_runs=30,reused_updates=7680,confirmation_previously_seen=True,resources_from_different_dates=True))
 dump(ROOT/'checks/input_audit_phase15.json',dict(status='passed',source_phase14_lock_sha256=sha(source/'configs/input_lock_phase14.json'),
   models=2,splits=10,all_split_ids_disjoint=True,Q_R_scales_verified=True,reused_runs=30,checkpoint_identity_verified=30,
   original_records_recomputed=30720,confirmation_compatible=sum(r['confirmation_compatible'] for r in old),
   private_or_confirmation_model_scoring=False,created_unix=time.time()))
 print('PHASE15_INPUTS_PASSED 30 historical references',flush=True)
if __name__=='__main__':run()

