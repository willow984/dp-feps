"""Recheck unchanged PM256 sigma with original dual-grid PLD/PRV guards."""
import time
from settings import ROOT,read_json,dump,sha
from phase15_spec import SIGMA,EPSILON_UPPER
from calibrate_phase13 import all_checks,rdp

def run():
 p=ROOT/'checks/accounting_PM256_phase15.json'
 if p.exists():raise RuntimeError('Accounting receipt already exists')
 old=ROOT.parent/'dpgrape_multimodel_phase14_vocab_lora_4090_20261013/checks/accounting_phase14/accounting_PM_phase14.json'
 prev=read_json(old)
 for k,v in dict(status='passed',task='PM',logical_updates=256,q=.25,divisor=256,N=1024,C=.5,delta=1e-5,sigma=SIGMA,sigma_changed=False).items():
  if prev.get(k)!=v:raise RuntimeError('Previous accounting context '+k)
 context=dict(task='PM',q=.25,steps=256,divisor=256);result=all_checks(SIGMA,context)
 if result['epsilon_upper']>EPSILON_UPPER:raise RuntimeError('Fixed sigma exceeded registered epsilon')
 dump(p,dict(status='passed',phase=15,task='PM',logical_updates=256,q=.25,divisor=256,N=1024,C=.5,delta=1e-5,sigma=SIGMA,
  epsilon_target_upper=EPSILON_UPPER,sigma_changed=False,**result,rdp_reference=rdp(SIGMA,context),
  one_joint_gaussian_event_per_update=True,empty_batches_accounted=True,group_cap_squared_sum=.25,
  gaussian_std_every_coordinate=SIGMA*.5,mass_guards_unchanged=True,normalized_mass=False,
  source_sha256={str(old):sha(old)},created_unix=time.time()))
 print('PM256_ACCOUNTING_PASSED',result['epsilon_upper'],flush=True)
if __name__=='__main__':run()
