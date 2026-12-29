"""Minimal fixed queue for Claude goal mode: GPUs 0/1 only, N workers per GPU, no retries, no early stop."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];PY=(ROOT/'runtime/python.txt').read_text().strip()
def global_count(gpu):
 """All of Claude's goal_train processes on this physical GPU (across queues), via /proc."""
 n=0
 for d in Path('/proc').iterdir():
  if not d.name.isdigit():continue
  try:
   cmd=(d/'cmdline').read_bytes()
   if b'goal_train.py' not in cmd:continue
   env=(d/'environ').read_bytes().split(b'\0')
   if f'CUDA_VISIBLE_DEVICES={gpu}'.encode() in env and str(ROOT).encode() in (d/'cwd').resolve().as_posix().encode():n+=1
  except Exception:pass
 return n
def main(job_file,per_gpu,label):
 jobs=json.load(open(ROOT/job_file));cfgdir=Path(job_file).stem.replace('_jobs','')
 pending=list(jobs);running={};log=open(ROOT/f'logs/queue_{label}.log','a')
 def say(*a):log.write(time.strftime('%Y-%m-%dT%H:%M:%S ')+' '.join(map(str,a))+'\n');log.flush()
 say('QUEUE_START',label,len(jobs),'per_gpu',per_gpu)
 env=dict(os.environ)
 for line in (ROOT/'runtime/env_phase20.sh').read_text().splitlines():
  if line.startswith('export '):
   for kv in line[7:].split():
    k,v=kv.split('=',1);env[k]=v.strip('"').replace('${CUDA_VISIBLE_DEVICES:-0}','0')
 while pending or running:
  for rid,(p,gpu) in list(running.items()):
   if p.poll() is not None:say('JOB_END',rid,'gpu',gpu,'exit',p.returncode);del running[rid]
  for gpu in (0,1):
   while pending and global_count(gpu)<per_gpu:
    rid=pending.pop(0);e=dict(env,CUDA_VISIBLE_DEVICES=str(gpu))
    out=open(ROOT/f'logs/{rid}.log','w')
    p=subprocess.Popen([PY,'-u','goal_train.py','--config',str(ROOT/f'configs/{cfgdir}/{rid}.json')],cwd=ROOT/'code',env=e,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    running[rid]=(p,gpu);say('JOB_START',rid,'gpu',gpu,'pid',p.pid);time.sleep(3)
  time.sleep(20)
 say('QUEUE_DONE',label)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
