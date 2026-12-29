"""Public-only exploration guard. Only newly authorized physical devices 0, 1, 2 and 3 are admitted."""
import json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FORBIDDEN={'private_train.json','confirmation.json','confirmation_mismatched.json'}
def storage_check():
 free=shutil.disk_usage(ROOT).free;size=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
 if free<300*2**30 or size>=200*2**30:raise RuntimeError(f'Exploration disk gate: free={free}, local={size}; stop new jobs')
 return dict(free_bytes=free,workspace_bytes=size)
def install(label,gpu=True):
 if gpu and os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','1','2','3'):raise RuntimeError('Claude goal mode: exactly one of physical GPU 0-3 must be visible')
 storage=storage_check();folder=ROOT/'records/access';folder.mkdir(parents=True,exist_ok=True)
 fd=os.open(folder/f'{label}_{os.getpid()}.jsonl',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 seen=set()
 def hook(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).absolute();mode=args[1];flags=args[2]
  write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
  if p.name.startswith(('private_train','confirmation')) or (p.name=='explore_audit.json' and os.environ.get('GOAL_S2_AUDIT')!='1') or (p.suffix=='.parquet' and p.name.startswith('validation')):raise PermissionError('Exploration forbids private/confirmation data: '+str(p))
  if str(p).startswith('/home/ly/projects/'):
   if write and not p.is_relative_to(ROOT):raise PermissionError('Exploration writes must stay in new root: '+str(p))
   if not write and not p.is_relative_to(ROOT) and '/environment/' not in str(p):raise PermissionError('Copy permitted source before exploration; external project read denied: '+str(p))
   if (str(p),write) not in seen:
    seen.add((str(p),write));os.write(fd,(json.dumps(dict(time=time.time(),path=str(p),write=write))+'\n').encode())
 sys.addaudithook(hook)
 if gpu:
  import torch
  if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one authorized physical GPU must be visible')
  torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(min(1.,29*2**30/torch.cuda.get_device_properties(0).total_memory),0)
 return storage
