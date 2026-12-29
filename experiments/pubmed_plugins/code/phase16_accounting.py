"""Fixed sigma verification only; no noise search, normalized PLD or relaxed guards."""
import os,time
os.environ['CUDA_VISIBLE_DEVICES']=''
from settings import ROOT,read_json,dump,sha
from phase16_spec import TASKS
from calibrate_multimodel import pld_check,prv_check
def run():
 for task,ctx in TASKS.items():
  p=ROOT/f'checks/accounting_{task}_phase16.json'
  if p.exists():raise RuntimeError('Do not replace existing accounting receipt')
  source=ROOT/f'records/source_accounting_{task}.json';old=read_json(source)
  for k,v in dict(N=ctx['N'],q=ctx['q'],divisor=ctx['divisor'],C=ctx['C'],sigma=ctx['sigma'],logical_updates=ctx['steps'],delta=1e-5).items():
   if old.get(k)!=v:raise RuntimeError('Historical accounting mismatch '+task+'/'+k)
  c,f=[pld_check(ctx['sigma'],g,q=ctx['q'],steps=ctx['steps'],query_delta=1e-5-1e-8) for g in (.001,.0005)]
  pcheck=prv_check(ctx['sigma'],q=ctx['q'],steps=ctx['steps']);upper=max(v['epsilon_upper'] for v in (c,f,pcheck))
  if upper>ctx['epsilon_upper']:raise RuntimeError('Unchanged operating point exceeds historical bound '+task)
  dump(p,dict(status='passed',phase=16,task=task,**ctx,logical_updates=ctx['steps'],delta=1e-5,coarse=c,fine=f,prv=pcheck,verified_epsilon_upper=upper,
   sigma_changed=False,mass_guards_unchanged=True,normalized_mass=False,one_joint_event_per_logical_update=True,group_cap_squared_sum=ctx['C']**2,
   source_sha256={str(source):sha(source)},created_unix=time.time()))
  print('FIXED_ACCOUNTING_PASSED',task,upper,flush=True)
if __name__=='__main__':run()
