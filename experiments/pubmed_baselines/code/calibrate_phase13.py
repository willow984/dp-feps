"""Explicit task/q/T/divisor calibration, retained PLD/PRV guards; CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,math,time,inspect,hashlib,importlib.metadata
from pathlib import Path
import calibrate_multimodel as legacy
from opacus.accountants import RDPAccountant
PM_SIGMA=7.971062940536152;PM_TARGET=2.989969171598826
SST_SIGMA=3.080323512232441;SST_TARGET=2.766660472433619

def validate_context(task,q,steps,divisor):
 if (task=='PM' and (q!=.25 or steps not in (256,512))) or (task=='SST2' and (q!=1/16 or steps not in (500,1000,2000))) or task not in ('PM','SST2') or divisor!=1024*q:raise ValueError('Wrong task/q/T/Nq accounting context')

def evaluate(sigma,*,task,q,steps,divisor,grid=None):
 validate_context(task,q,steps,divisor)
 if sigma is None or not math.isfinite(sigma) or sigma<=0:raise ValueError('Finite positive sigma required')
 if grid is not None:
  x=legacy.pld_check(sigma,grid,q=q,steps=steps,query_delta=1e-5-1e-8)
  if x['logical_updates']!=steps or x['sampling_probability']!=q:raise RuntimeError('PLD horizon/q mismatch')
 else:x=dict(legacy.prv_check(sigma,q=q,steps=steps),logical_updates=steps,sampling_probability=q)
 return dict(x,task=task,q=q,divisor=divisor,N=1024,sigma=sigma)

def all_checks(sigma,context):
 c,f=[evaluate(sigma,grid=g,**context) for g in (.001,.0005)];p=evaluate(sigma,**context)
 return dict(coarse=c,fine=f,prv=p,epsilon_upper=max(v['epsilon_upper'] for v in (c,f,p)))

def rdp(sigma,context):
 a=RDPAccountant();a.history=[(float(sigma),context['q'],context['steps'])];upper,order=a.get_privacy_spent(delta=1e-5)
 return dict(epsilon_upper=float(upper),best_order=float(order),logical_updates=context['steps'],q=context['q'],used_for_admission=False)

def dumpnew(p,v):
 with Path(p).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def search(*,task,q,steps,divisor,target,initial_sigma,trace_path):
 context=dict(task=task,q=q,steps=steps,divisor=divisor);validate_context(**context)
 with Path(trace_path).open('x') as log:
  def probe(sigma,full=False):
   try:
    x=all_checks(sigma,context) if full else evaluate(sigma,grid=.001,**context)
    log.write(json.dumps(dict(status='passed',sigma=sigma,target=target,full=full,context=context,result=x),allow_nan=False)+'\n');log.flush();return x
   except Exception as e:
    log.write(json.dumps(dict(status='rejected',sigma=sigma,target=target,full=full,context=context,error=repr(e)))+'\n');log.flush();raise
  lo,hi=initial_sigma*.9,initial_sigma*1.1
  for _ in range(30):
   if probe(lo)['epsilon_upper']>target:break
   lo*=.9
  else:raise RuntimeError('Unable to establish lower bracket')
  for _ in range(30):
   if probe(hi)['epsilon_upper']<=target:break
   hi*=1.1
  else:raise RuntimeError('Unable to establish upper bracket')
  bracket=[lo,hi]
  for i in range(24):
   mid=(lo+hi)/2
   if probe(mid)['epsilon_upper']<=target:hi=mid
   else:lo=mid
  for adjustment in range(40):
   x=probe(hi,True)
   if x['epsilon_upper']<=target:break
   hi*=1.00005
  else:raise RuntimeError('Final all-check target not met')
  gap=target-x['epsilon_upper']
  if not 0<=gap<=.001:raise RuntimeError('Budget matching priority .001 unmet; inspect numerics, hard limit .01')
 return dict(status='passed',task=task,q=q,logical_updates=steps,N=1024,divisor=divisor,C=.5,delta=1e-5,sigma=hi,**x,
  epsilon_target_upper=target,gap_from_target=gap,initial_guess=initial_sigma,verified_initial_bracket=bracket,binary_search_iterations=24,final_safety_adjustments=adjustment,
  rdp_reference=rdp(hi,context),mass_guards_unchanged=True,normalized_mass=False,scope='single model add/remove complete record; one joint Gaussian per step',numerical_scope='original float PLD/PRV bounds; not real interval certification')

def run(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=False)
 provenance=dict(source_sha256={str(Path(p).resolve()):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (__file__,inspect.getfile(legacy),inspect.getfile(RDPAccountant))},package_versions={n:importlib.metadata.version(n) for n in ('numpy','scipy','dp-accounting','torch','opacus')})
 for task,T,q,div,sigma,target in [('PM',512,.25,256,PM_SIGMA,PM_TARGET),('SST2',1000,1/16,64,SST_SIGMA,SST_TARGET)]:
  ctx=dict(task=task,q=q,steps=T,divisor=div);x=all_checks(sigma,ctx)
  if x['epsilon_upper']>target:raise RuntimeError('Old accounting regression failed')
  v=dict(status='passed',task=task,q=q,logical_updates=T,divisor=div,N=1024,C=.5,delta=1e-5,sigma=sigma,**x,epsilon_target_upper=target,gap_from_target=target-x['epsilon_upper'],rdp_reference=rdp(sigma,ctx),sigma_changed=False,**provenance)
  dumpnew(out/f'accounting_{task}_{T}_phase13.json',v);print('OLD_ACCOUNTING_PASSED',task,T,x['epsilon_upper'],flush=True)
 for T in (500,2000):
  v=search(task='SST2',q=1/16,steps=T,divisor=64,target=SST_TARGET,initial_sigma=SST_SIGMA*math.sqrt(T/1000),trace_path=out/f'search_SST2_{T}.jsonl');v.update(provenance)
  dumpnew(out/f'accounting_SST2_{T}_phase13.json',v);print('SST_CALIBRATED',T,v['sigma'],v['epsilon_upper'],v['gap_from_target'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
