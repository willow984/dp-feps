"""G0-6: formal runner for the goal engine (private_train -> confirmation). Code path = goal_train.py; differences:
- Refuses to run unless GOAL_FORMAL_AUTH names records/authorization_*.json with approved_by='user', formal=true and a
  run_id prefix matching this run. The check happens before any data or model is loaded.
- Trains on private_train; evaluates ONLY at the final step, on confirmation (+ confirmation_mismatched for MNLI), with
  phase16_tasks.evaluate (byte-identical to the code behind the paper's formal tables). No intermediate evaluation.
- Dry mode (GOAL_FORMAL_DRY=1): same code with public_train / public_select, output under results/tests/<run_id>_dry.
  Used to test this file without touching private data.
Usage: GOAL_FORMAL_AUTH=records/authorization_X.json python code/g0_formal_train.py --config <json>
"""
import argparse,os,time,json,signal,traceback
from pathlib import Path
import torch
from settings import ROOT,read_json,dump,sha,setup_torch,model
from phase16_tasks import data,loss_fn,evaluate as task_evaluate
from goal_train import build
from phase20_safety import install
from mechanism import Streams

def authorize(row):
 dry=os.environ.get('GOAL_FORMAL_DRY')=='1'
 assert row['stage']=='formal' and row['purpose']=='formal' and row['public_data_only'] is False,'Not a formal row'
 assert row['train_split']=='private_train' and row['evaluation_split']=='confirmation','Formal splits'
 assert row.get('auxiliary_split') in (None,'confirmation_mismatched') and (row.get('auxiliary_split') is None or row['task']=='MNLI')
 if dry:return dict(dry=True)
 p=os.environ.get('GOAL_FORMAL_AUTH')
 if not p:raise PermissionError('Formal run needs GOAL_FORMAL_AUTH (user approval record)')
 path=(ROOT/p).resolve()
 if path.parent!=(ROOT/'records').resolve() or not path.name.startswith('authorization_'):raise PermissionError('Authorization must be records/authorization_*.json')
 a=read_json(path)
 if a.get('approved_by')!='user' or a.get('formal') is not True:raise PermissionError('Authorization is not a user-approved formal record')
 if not any(row['run_id'].startswith(x) for x in a.get('run_id_prefixes',[])):raise PermissionError('run_id not covered by authorization')
 return dict(dry=False,authorization=str(path.relative_to(ROOT)),authorization_sha256=sha(path))

def install_formal(label):
 """phase20_safety.install with one change: private_train/confirmation files may be READ, only under ROOT/data.
 Every access is logged to records/access/. explore_audit and parquet validation files stay forbidden."""
 import sys,phase20_safety as S
 if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','1','2','3'):raise RuntimeError('Exactly one of physical GPU 0-3 must be visible')
 storage=S.storage_check();folder=ROOT/'records/access';folder.mkdir(parents=True,exist_ok=True)
 fd=os.open(folder/f'{label}_{os.getpid()}.jsonl',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);seen=set();data_root=(ROOT/'data').resolve()
 def hook(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).absolute();mode=args[1];flags=args[2]
  write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
  if p.name.startswith(('private_train','confirmation')) and (write or not p.resolve().is_relative_to(data_root)):raise PermissionError('Formal: private/confirmation data are read-only under data/: '+str(p))
  if p.name=='explore_audit.json' or (p.suffix=='.parquet' and p.name.startswith('validation')):raise PermissionError('Formal run forbids exploration audit / validation parquet: '+str(p))
  if str(p).startswith('/home/ly/projects/'):
   if write and not p.is_relative_to(ROOT):raise PermissionError('Writes must stay in root: '+str(p))
   if not write and not p.is_relative_to(ROOT) and '/environment/' not in str(p):raise PermissionError('External project read denied: '+str(p))
   if (str(p),write) not in seen:
    seen.add((str(p),write));os.write(fd,(json.dumps(dict(time=time.time(),path=str(p),write=write))+'\n').encode())
 sys.addaudithook(hook)
 if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one authorized physical GPU must be visible')
 torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(min(1.,24*2**30/torch.cuda.get_device_properties(0).total_memory),0)
 return storage

def run(path):
 row=read_json(path);rid=row['run_id'];auth=authorize(row);dry=auth['dry']
 install('dry_'+rid) if dry else install_formal('formal_'+rid)  # dry keeps the full public-only guard
 setup_torch()
 train_split,eval_split=('public_train','public_select') if dry else ('private_train','confirmation')
 aux_split=None if dry else row.get('auxiliary_split')
 out=ROOT/('results/tests' if dry else 'results/formal')/(rid+('_dry' if dry else ''));out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',row)
 start=time.time();meta=dict(status='initializing',run_id=rid,stage=row['stage'],pid=os.getpid(),gpu_visible=os.environ['CUDA_VISIBLE_DEVICES'],started_unix=start,
  completed_updates=0,accountant_events=0,train_split=train_split,evaluation_split=eval_split,auxiliary_split=aux_split,confirmation_evaluated=False,config_sha256=sha(path),**auth);dump(out/'metadata.json',meta)
 def interrupt(*_):raise InterruptedError('Explicit interruption; keep all outputs')
 for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupt)
 try:
  mname=row.get('model_name','roberta-base');assert mname in ('roberta-base','roberta-large')
  train=data(row['task'],'roberta-base',train_split);assert dry or len(train)==row['N'];N=len(train) if dry else row['N']
  net=model(row['seed'],model_name=mname);eng=build(net,row,loss_fn(row['task']));dump(out/'manifest.json',eng.manifest())
  streams=Streams();assert not streams.testing and len({id(streams.sample),id(streams.core),id(streams.tail)})==3
  meta.update(status='running',requested_updates=row['steps'],core_coordinates=eng.core_coordinates,tail_coordinates=eng.tail_size);dump(out/'metadata.json',meta)
  seconds=0.;torch.cuda.reset_peak_memory_stats();q=row['q']
  with (out/'events.jsonl').open('x') as events:
   for step in range(1,row['steps']+1):
    clock=time.monotonic();net.train();idx=torch.where(torch.rand(N,generator=streams.sample)<q)[0].tolist();eng.begin_step()
    for i in idx:eng.accumulate(train[i],row['seed']*10**9+(step*4+1)*1024+i)
    info=eng.finish_step(streams);torch.cuda.synchronize();duration=time.monotonic()-clock;seconds+=duration
    events.write(json.dumps(dict(event='protected_update',step=step,records=len(idx),step_seconds=duration,**info))+'\n');events.write(json.dumps(dict(event='accountant_commit',step=step,q=q,sigma=row['sigma'],planned_horizon=row.get('planned_horizon',row['steps']),public_only=dry))+'\n');events.flush()
    meta.update(completed_updates=step,accountant_events=step,training_seconds=seconds,mean_step_seconds=seconds/step);dump(out/'metadata.json',meta)
    if step%25==0 or step==row['steps']:print('PROGRESS',rid,f'{step}/{row["steps"]}',f'mean_step={seconds/step:.3f}s',flush=True)
  eng.check_frozen();del train
  clock=time.monotonic();rows=data(row['task'],'roberta-base',eval_split);final=task_evaluate(net,rows,row['task'],out/f'evaluation_step_{row["steps"]:04d}.jsonl')
  aux=task_evaluate(net,data(row['task'],'roberta-base',aux_split),row['task'],out/f'auxiliary_mismatched_step_{row["steps"]:04d}.jsonl') if aux_split else None
  meta['confirmation_evaluated']=not dry;evaluation_seconds=time.monotonic()-clock
  state=eng.small_public_state();torch.save(dict(parameters=state,run_id=rid,scope='Biases and shared8x4 vocabulary coefficients only'),out/'small_parameters.pt')
  metric=dict(status='complete',run_id=rid,stage=row['stage'],dry=dry,steps=row['steps'],accountant_events=eng.step_count,training_seconds=seconds,evaluation_seconds=evaluation_seconds,
   final_evaluation=final,auxiliary_evaluation=aux,evaluation_split=eval_split,total_seconds=time.time()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,epsilon_upper=row['epsilon_upper'],delta=row['delta'],sigma=row['sigma'],
   artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='metadata.json'})
  assert eng.step_count==row['steps'];dump(out/'metrics.json',metric);meta.update(status='complete',finished_unix=time.time());dump(out/'metadata.json',meta);print('FORMAL_COMPLETE' if not dry else 'DRY_COMPLETE',rid,flush=True)
 except BaseException as error:
  meta.update(status='interrupted' if isinstance(error,InterruptedError) else 'failed',error_type=type(error).__name__,error=str(error),finished_unix=time.time());dump(out/'metadata.json',meta);(out/'failure_traceback.txt').write_text(traceback.format_exc());raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(Path(a.config).resolve())
