"""One fixed phase16 task job; only explicit public checks may use2 or20 updates."""
import argparse,gc,json,os,signal,time
from pathlib import Path
import torch
from settings import ROOT,dump,model,read_json,setup_torch,sha
from phase16_engine import build,fingerprint
from phase16_contract import get_job
from phase16_spec import core_rate,tail_rate,grouped
from phase16_lock import verify
from mechanism import Streams
from fields import raw_view
from pubmed_v1.mlm import record_logits
from phase16_tasks import data,logits,evaluate,relative_data

def run(args):
 check=args.check_mode is not None;row=get_job(args.stage,args.run_id,allow_check=check)
 if check!=row['check_only']:raise ValueError('Full/check routing mismatch')
 if check:
  if not args.check_output:raise ValueError('Isolated check output required')
  out=Path(args.check_output).resolve()
  if not out.is_relative_to((ROOT/'checks').resolve()):raise ValueError('Check output must remain inside checks/')
  steps=20 if args.check_mode=='benchmark' else 2;lock=None
 else:
  if args.check_output:raise ValueError('No full job output override')
  out=ROOT/'results'/row['stage']/row['run_id'];steps=row['steps'];lock=verify()
 out.mkdir(parents=True,exist_ok=False)
 refs=row['selection_refs'];meta=dict(status='initializing',phase=16,run_id=row['run_id'],unit=row['unit'],model_name=row['model_name'],task=row['task'],
  method=row['method'],stage=row['stage'],search_stage=row['search_stage'],candidate=row['candidate'],core_candidate=row['core_candidate'],
  tail_candidate=row['tail_candidate'],seed=row['seed'],schedule=row['schedule'],smoke=check,check_mode=args.check_mode,
  requested_updates=steps,attempted_updates=0,completed_updates=0,accountant_events=0,planned_horizon=row['steps'],
  sigma=row['sigma'],q=row['q'],N=row['N'],C=row['C'],delta=1e-5,divisor=row['divisor'],epsilon_upper=None if check else row['epsilon_upper'],
  verified_accounting_upper=read_json(ROOT/row['accounting_receipt_path'])['verified_epsilon_upper'],
  train_split=row['train_split'],evaluation_split=row['evaluation_split'],public_data_only=check or row['stage']=='public',
  confirmation_evaluated=False,secure_randomness=True,from_original_pretrained=True,checkpoint_resumption_supported=False,
  raw_gradients_saved=False,private_losses_saved=False,sample_indices_saved=False,selection_refs=refs,
  static_lock_sha256=lock,jobs_sha256=sha(ROOT/'configs/jobs_phase16.json'),accounting_receipt_sha256=row['accounting_receipt_sha256'],
  geometry_sha256=row['geometry_sha256'],historical_inheritance_ref=row['historical_inheritance_ref'],auxiliary_split=row['auxiliary_split'],initial_learning_rate=core_rate(row,1),initial_tail_learning_rate=tail_rate(row,1),
  current_learning_rate=core_rate(row,1),current_tail_learning_rate=tail_rate(row,1),lr_logical_step=0,
  projection_refresh_every=row['projection_refresh_every'],clipping='product_ball' if grouped(row['method']) else 'global',
  pid=os.getpid(),gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),actual_memory_cap_gib=24,attempt=1,
  aggregation_dtype='FP64',secure_noise_draw_dtype='FP32 (original Opacus implementation)',
  automatic_time_stop=False,automatic_retry=False,started_unix=time.time())
 dump(out/'config.json',row);dump(out/'metadata.json',meta)
 def stop(*_):raise InterruptedError('Interrupted; output retained; no retry')
 for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,stop)
 started=time.monotonic()
 try:
  setup_torch();torch.cuda.set_device(0)
  torch.cuda.set_per_process_memory_fraction(min(1.,24*2**30/torch.cuda.get_device_properties(0).total_memory),0)
  train=data(row['task'],row['model_name'],row['train_split']);evaluation=data(row['task'],row['model_name'],row['evaluation_split'])
  auxiliary=data(row['task'],row['model_name'],row['auxiliary_split']) if row['auxiliary_split'] else None
  if len(train)!=row['N'] or len(evaluation)!=(row['public_select_size'] if row['stage']=='public' else row['confirmation_size']):raise RuntimeError('Data capacity changed')
  if check and args.check_mode=='smoke':train=train[:2];evaluation=evaluation[:2]
  load_start=time.monotonic();net=model(row['seed'],model_name=row['model_name']);net.eval()
  with torch.no_grad():initial=logits(net,evaluation[0],row['task']).cpu() if check else None
  pretrained_coordinates=sum(p.numel() for p in net.parameters())
  worker=build(net,row)
  projection_regression=None
  if check and args.check_mode=='smoke' and row['task']!='PM' and row['method'] in ('G-F','G-H32'):
   # Real architecture, original source engine, all three public projection seeds.
   import importlib.util
   from phase16_spec import CELLS,SEEDS
   from phase16_engine import PluginEngine
   from phase16_tasks import loss_fn
   source=ROOT/f'checks/legacy/phase{CELLS[row["unit"]]["source_phase"]}/baseline_engine.py'
   spec=importlib.util.spec_from_file_location('phase16_original_projection_engine',source);legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
   proof=[]
   for projection_seed in SEEDS:
    original=model(projection_seed,model_name=row['model_name'])
    old=legacy.BaselineEngine(original,'DP_GRAPE',projection_seed,rank=16)
    # Build the new adapter on a separate original pretrained model. No updates occur.
    temporary=model(projection_seed,model_name=row['model_name']);new=PluginEngine(temporary,dict(row,seed=projection_seed),loss_fn(row['task']))
    expected={b['name']:b for b in old.blocks if b['projected']};actual={b['name']:b for b in new.engine.blocks if b['projected']}
    if set(expected)!=set(actual) or any(expected[n]['projection_seed']!=actual[n]['projection_seed'] or not torch.equal(expected[n]['projection'],actual[n]['projection']) for n in expected):raise RuntimeError('Real-model historical GRAPE projection mismatch')
    proof.append(dict(seed=projection_seed,projected_blocks=len(expected),bitwise_equal=True));del old,new,original,temporary;gc.collect();torch.cuda.empty_cache()
   projection_regression=dict(status='passed',source_sha256=sha(source),seeds=proof)
   dump(out/'projection_regression.json',projection_regression)
  if check:
   with torch.no_grad():plugged=logits(net,evaluation[0],row['task']).cpu()
   if not torch.equal(initial,plugged):raise RuntimeError('Zero vocabulary/LoRA delta changed initial prediction')
  load_seconds=time.monotonic()-load_start
  before=fingerprint(net);streams=Streams()
  if streams.testing or len({id(streams.sample),id(streams.core),id(streams.tail)})!=3:raise RuntimeError('Independent secure RNG required')
  meta.update(status='running',total_coordinates=worker.total_coordinates,core_coordinates=worker.core_coordinates,
   tail_coordinates=worker.tail_size,parameter_coordinates=worker.parameter_coordinates,
   pretrained_parameter_coordinates=pretrained_coordinates,
   actual_trainable_parameter_coordinates=sum(p.numel() for p in net.parameters() if p.requires_grad),
   per_record_raw_gradient_bytes_FP32=4*worker.parameter_coordinates,
   per_record_projected_query_bytes_FP32=4*worker.total_coordinates,accumulation_bytes_FP64=8*worker.total_coordinates,
   vocabulary_gradient_bytes_FP32=4*worker.tail_size,actual_gpu=torch.cuda.get_device_name(0),
   model_loading_seconds=load_seconds,actual_python=str(Path(__import__('sys').executable).resolve()),
   peak_measurement_range='reset immediately before training; includes training and final evaluation; excludes loading/reload/hash',
   train_data_sha256=sha(ROOT/relative_data(row['task'],row['model_name'],row['train_split'])),
   evaluation_data_sha256=sha(ROOT/relative_data(row['task'],row['model_name'],row['evaluation_split'])))
  dump(out/'metadata.json',meta);dump(out/'manifest.json',worker.manifest())
  curves=[];evaluation_seconds=0.;training_seconds=0.;times=[];empty=0
  def score(step):
   nonlocal evaluation_seconds
   tick=time.monotonic();metrics=evaluate(net,evaluation,row['task'],out/f'evaluation_step_{step:04d}.jsonl')
   auxmetrics=evaluate(net,auxiliary,row['task'],out/f'auxiliary_mismatched_step_{step:04d}.jsonl') if auxiliary is not None else None
   torch.cuda.synchronize();evaluation_seconds+=time.monotonic()-tick
   curves.append(dict(step=step,stage=row['stage'],task=row['task'],candidate=row['candidate'],core_candidate=row['core_candidate'],
    tail_candidate=row['tail_candidate'],learning_rate=core_rate(row,step) if step else None,tail_learning_rate=tail_rate(row,step) if step else None,
    sigma=row['sigma'],calibrated_horizon=row['steps'],metrics=metrics,auxiliary_metrics=auxmetrics));dump(out/'curve.json',curves)
  if check:score(0)
  torch.cuda.reset_peak_memory_stats()
  with (out/'events.jsonl').open('x') as events:
   for step in range(1,steps+1):
    tick=time.monotonic();net.train()
    indices=(list(range(len(train))) if step==1 else []) if check and args.check_mode=='smoke' else torch.where(torch.rand(row['N'],generator=streams.sample)<row['q'])[0].tolist()
    if check:empty+=int(not indices)
    meta['attempted_updates']+=1;dump(out/'metadata.json',meta);worker.begin_step()
    for index in indices:worker.accumulate(train[index],dropout_seed=row['seed']*10**9+(step*4+1)*1024+index)
    info=worker.finish_step(streams)
    if info['gaussian_events']!=1 or info['divisor']!=row['divisor'] or worker.step_count!=step:raise RuntimeError('Logical/accountant clock mismatch')
    torch.cuda.synchronize();duration=time.monotonic()-tick;training_seconds+=duration
    if check:times.append(duration)
    meta.update(completed_updates=step,accountant_events=step,training_seconds=training_seconds,mean_step_seconds=training_seconds/step,
                current_learning_rate=info['learning_rate'],current_tail_learning_rate=info['tail_learning_rate'],lr_logical_step=step)
    events.write(json.dumps(dict(step=step,event='protected_update',stage=row['stage'],task=row['task'],step_seconds=duration,**info))+'\n')
    events.write(json.dumps(dict(step=step,event='accountant_commit',public_only=meta['public_data_only'],q=row['q'],sigma=row['sigma'],
      calibrated_horizon=row['steps'],accounting_receipt_sha256=row['accounting_receipt_sha256']))+'\n');events.flush();dump(out/'metadata.json',meta)
    if step%4==0 or step==steps:print(f'PROGRESS {row["run_id"]} step={step}/{steps} mean_step_seconds={training_seconds/step:.3f}',flush=True)
  score(steps);worker.check_frozen();after=fingerprint(net)
  if before!=after:raise RuntimeError('Frozen parameters/buffers changed')
  dump(out/'frozen_hashes.json',dict(status='passed',before=before,after=after));dump(out/'final_manifest.json',worker.manifest())
  peak=torch.cuda.max_memory_allocated()/2**30;reserved=torch.cuda.max_memory_reserved()/2**30
  if reserved>24:raise RuntimeError('24GiB process budget exceeded')
  meta['confirmation_evaluated']=row['evaluation_split']=='confirmation';meta['auxiliary_evaluated']=auxiliary is not None
  identity={k:meta[k] for k in ('phase','unit','run_id','stage','search_stage','task','model_name','method','seed','candidate','core_candidate','tail_candidate',
   'schedule','completed_updates','planned_horizon','static_lock_sha256','jobs_sha256','selection_refs','sigma','q','divisor','train_split','evaluation_split',
   'historical_inheritance_ref','auxiliary_split','initial_learning_rate','current_learning_rate','current_tail_learning_rate','lr_logical_step','geometry_sha256','accounting_receipt_sha256')}
  save_start=time.monotonic();torch.save(dict(model=net.state_dict(),identity=identity),out/'final.tmp');(out/'final.tmp').replace(out/'final.pt')
  checkpoint_hash=sha(out/'final.pt');save_seconds=time.monotonic()-save_start;roundtrip=None
  if check:
   net.eval()
   with torch.no_grad():expected=logits(net,evaluation[0],row['task']).cpu()
   del net,worker;gc.collect();torch.cuda.empty_cache()
   restored=model(row['seed'],model_name=row['model_name']);rw=build(restored,row)
   saved=torch.load(out/'final.pt',map_location='cpu',weights_only=True)
   if saved['identity']!=identity:raise RuntimeError('Reload identity mismatch')
   restored.load_state_dict(saved['model'],strict=True);rw.after_reload();restored.eval()
   with torch.no_grad():actual=logits(restored,evaluation[0],row['task']).cpu()
   roundtrip=float((actual-expected).abs().max())
   if not torch.equal(actual,expected):raise RuntimeError('Reload changed final prediction')
  if not check and verify()!=lock:raise RuntimeError('Inputs changed during run')
  metrics=dict(status='complete',phase=16,run_id=row['run_id'],unit=row['unit'],model_name=row['model_name'],method=row['method'],task=row['task'],
   stage=row['stage'],search_stage=row['search_stage'],seed=row['seed'],candidate=row['candidate'],core_candidate=row['core_candidate'],tail_candidate=row['tail_candidate'],
   schedule=row['schedule'],steps=steps,planned_horizon=row['steps'],sigma=row['sigma'],epsilon_upper=meta['epsilon_upper'],
   final_evaluation=curves[-1],training_seconds=training_seconds,evaluation_seconds=evaluation_seconds,
   model_loading_seconds=load_seconds,saving_seconds=save_seconds,total_seconds=time.monotonic()-started,
   peak_allocated_gib=peak,peak_reserved_gib=reserved,checkpoint_sha256=checkpoint_hash,checkpoint_roundtrip_max_abs=roundtrip,
   total_coordinates=meta['total_coordinates'],core_coordinates=meta['core_coordinates'],tail_coordinates=meta['tail_coordinates'],
   per_record_raw_gradient_bytes_FP32=meta['per_record_raw_gradient_bytes_FP32'],per_record_projected_query_bytes_FP32=meta['per_record_projected_query_bytes_FP32'],
   static_lock_sha256=lock,selection_refs=refs,historical_inheritance_ref=row['historical_inheritance_ref'],public_data_only=meta['public_data_only'])
  if check:metrics.update(check_mode=args.check_mode,step_times=times,empty_updates=empty,initial_logits_bitwise_equal=True,mean_step_seconds=training_seconds/steps)
  dump(out/'metrics.json',metrics)
  meta.update(status='complete',checkpoint_sha256=checkpoint_hash,private_complete=not check and row['stage']=='formal',
               public_complete=not check and row['stage']=='public',finished_unix=time.time(),wall_seconds=time.monotonic()-started)
  dump(out/'metadata.json',meta);print('TRAIN_COMPLETE',row['run_id'],flush=True)
 except BaseException as e:
  meta.update(status='interrupted' if isinstance(e,InterruptedError) else 'failed',error_type=type(e).__name__,error=str(e),finished_unix=time.time())
  dump(out/'metadata.json',meta);raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['public','formal'],required=True);p.add_argument('--run-id',required=True)
 p.add_argument('--check-mode',choices=['smoke','benchmark']);p.add_argument('--check-output');run(p.parse_args())
