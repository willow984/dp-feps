"""Claude goal-mode public runner (derived from phase25 train_breadth); no full model checkpoints."""
import argparse,os,time,json,signal,traceback
from pathlib import Path
import torch
from settings import ROOT,read_json,dump,sha,setup_torch,model
from phase16_tasks import data,loss_fn
from goal_engine import build as h32_build
from goal_baselines import build as baseline_build
def build(net,row,loss_fn):return baseline_build(net,row,loss_fn) if row['method'] in ('DP_ADAM','DP_LORA') else h32_build(net,row,loss_fn)
from phase24_evaluation import evaluate,records
from phase20_safety import install
from mechanism import Streams

def run(path):
 row=read_json(path);rid=row['run_id'];install('train_'+rid);setup_torch();assert row['public_data_only'] and row['train_split']=='public_train' and set(row['evaluation_splits'])<={'public_select','explore_dev','explore_audit'} and ('explore_audit' not in row['evaluation_splits'] or (row['stage']=='goal_S2' and os.environ.get('GOAL_S2_AUDIT')=='1'))
 out=ROOT/('results/runs' if row['purpose']=='matrix' else 'results/tests')/rid;out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',row)
 start=time.time();meta=dict(status='initializing',run_id=rid,stage=row['stage'],pid=os.getpid(),gpu_visible=os.environ['CUDA_VISIBLE_DEVICES'],started_unix=start,completed_updates=0,accountant_events=0,public_data_only=True,config_sha256=sha(path));dump(out/'metadata.json',meta)
 def interrupt(*_):raise InterruptedError('Explicit interruption; keep all outputs')
 for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupt)
 try:
  train=data(row['task'],'roberta-base','public_train');assert len(train)==row['N']
  mname=row.get('model_name','roberta-base');assert mname in ('roberta-base','roberta-large')  # G0: data files are byte-identical for base/large (same tokenizer)
  net=model(row['seed'],model_name=mname);eng=build(net,row,loss_fn(row['task']));dump(out/'manifest.json',eng.manifest())
  streams=Streams();assert not streams.testing and len({id(streams.sample),id(streams.core),id(streams.tail)})==3
  initial_bias={n:p.detach().cpu().clone() for n,p in net.named_parameters() if p.requires_grad and p.ndim==1}
  meta.update(status='running',requested_updates=row['steps'],core_coordinates=eng.core_coordinates,tail_coordinates=eng.tail_size);dump(out/'metadata.json',meta)
  seconds=0.;evaluations={};torch.cuda.reset_peak_memory_stats()
  with (out/'events.jsonl').open('x') as events:
   for step in range(1,row['steps']+1):
    clock=time.monotonic();net.train();idx=torch.where(torch.rand(row['N'],generator=streams.sample)<row['q'])[0].tolist();eng.begin_step()
    for i in idx:eng.accumulate(train[i],row['seed']*10**9+(step*4+1)*1024+i)
    info=eng.finish_step(streams);torch.cuda.synchronize();duration=time.monotonic()-clock;seconds+=duration
    events.write(json.dumps(dict(event='protected_update',step=step,records=len(idx),step_seconds=duration,**info))+'\n');events.write(json.dumps(dict(event='accountant_commit',step=step,q=row['q'],sigma=row['sigma'],planned_horizon=row.get('planned_horizon',row['steps']),public_only=True))+'\n');events.flush()
    meta.update(completed_updates=step,accountant_events=step,training_seconds=seconds,mean_step_seconds=seconds/step);dump(out/'metadata.json',meta)
    if step in row['evaluation_steps']:
     evaluations[str(step)]={}
     for split in row['evaluation_splits']:
      if split=='explore_audit' and step!=row['steps']:continue
      assert split in ('public_select','explore_dev') or (split=='explore_audit' and step==row['steps'])
      values,source=records(row['task'],split);clock=time.monotonic();name=f'evaluation_{step:04d}_{split}.jsonl';metric=evaluate(net,values,row['task'],out/name,streams)
      metric.update(path=name,sha256=sha(out/name),data_sha256=sha(source),elapsed_seconds=time.monotonic()-clock);evaluations[str(step)][split]=metric;print('EVALUATION',rid,step,split,*(('sealed',) if split=='explore_audit' else (metric['accuracy'],metric['loss'])),flush=True)
     dump(out/'evaluations.json',evaluations)
    if step%25==0 or step==row['steps']:print('PROGRESS',rid,f'{step}/{row["steps"]}',f'mean_step={seconds/step:.3f}s',flush=True)
  eng.check_frozen();state=eng.small_public_state();torch.save(dict(parameters=state,run_id=rid,scope='Biases and shared8x4 vocabulary coefficients only'),out/'small_parameters.pt');assert (out/'small_parameters.pt').stat().st_size<20*2**20
  displacement={n:float((p.detach().cpu().double()-initial_bias[n].double()).square().sum()) for n,p in net.named_parameters() if n in initial_bias};dump(out/'bias_displacement.json',dict(l2=sum(displacement.values())**.5,squared_by_parameter=displacement))
  metric=dict(status='complete',run_id=rid,stage=row['stage'],steps=row['steps'],accountant_events=eng.step_count,training_seconds=seconds,mean_step_seconds=seconds/row['steps'],evaluations=evaluations,total_seconds=time.time()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,secure_randomness=True,public_data_only=True,epsilon_upper=row['epsilon_upper'],delta=row['delta'],sigma=row['sigma'],artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='metadata.json'})
  assert eng.step_count==row['steps'] and metric['peak_reserved_gib']<=24;dump(out/'metrics.json',metric);meta.update(status='complete',finished_unix=time.time());dump(out/'metadata.json',meta);print('TRAIN_COMPLETE',rid,flush=True)
 except BaseException as error:
  meta.update(status='interrupted' if isinstance(error,InterruptedError) else 'failed',error_type=type(error).__name__,error=str(error),finished_unix=time.time());dump(out/'metadata.json',meta);(out/'failure_traceback.txt').write_text(traceback.format_exc());raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();path=Path(a.config).resolve();rid=read_json(path)['run_id']
 run(path)
