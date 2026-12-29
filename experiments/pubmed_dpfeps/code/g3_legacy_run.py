"""G3-B: run one historical baseline job with the ORIGINAL training script of its source phase, for a new seed.

The source phase is a byte-identical, read-only copy in g3_legacy/<P>/ (records/G3_legacy_copy_<P>.json). This wrapper
changes exactly two names inside the original train module, nothing else:
  * job / get_job        -> returns cfg['row'] = the original formal R13 config.json with only seed and run_id changed;
  * verify_static/verify -> re-hashes the copy (code, configs, data, records) against the copy manifest; any change fails.
Training loop, engine, clipping, noise, schedules, data loading, evaluation and outputs are the original code.
G4-B (2026-11-04) adds: (a) check_changes: the row may differ from the source config only in the declared keys (seed,
run_id; for a changed privacy budget also sigma, epsilon_upper and a receipt inside the copy's checks/ whose hash, sigma
and context are verified); (b) for such rows on phase 16 only, phase16_engine.validate_context is wrapped so that sigma /
epsilon are checked against the verified receipt while every other key is still checked by the original function.

G4D (2026-11-07) adds phase 2 (copy g3_legacy/P2, train_phase2.job / verify_static; same argument branch as phase 3).
Formal mode needs GOAL_FORMAL_AUTH = records/authorization_*.json with approved_by='user', formal=true and a run_id prefix
match; checked before anything is loaded. An audit hook allows private_train/confirmation READS only under
g3_legacy/<P>/data, forbids writes to them, forbids explore_audit / validation parquet, forbids reading other projects
(except the shared Python environment) and limits writes to the copy's results/checks, records/access and vendor caches.
Accesses are logged to records/access/legacy_<run_id>_<pid>.jsonl.
Dry mode (--dry): the phase's own public check path (benchmark: full public batches, few steps); private files are forbidden.
Run with python -I (no script directory on sys.path) so that the copy's modules are imported, not this project's.
Usage: GOAL_FORMAL_AUTH=records/authorization_X.json python -I code/g3_legacy_run.py --config configs/g3/<run_id>.json [--dry]"""
import argparse,copy,hashlib,importlib,json,os,sys,time,types
from pathlib import Path
GOAL=Path(__file__).resolve().parents[1]
API={'P2':('train_phase2','job','verify_static'),'P3':('train_phase3','job','verify_static'),'P5':('train_phase5','job','verify_static'),'P6':('train_phase6','job','verify_static'),
     'P9':('train_phase9','job','verify_static'),'P15':('train_phase15','get_job','verify'),'P16':('train_phase16','get_job','verify')}
LOCKED_TOPS=('code','configs','data','records')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def authorize(cfg):
 row=cfg['row']
 assert cfg['stage']=='formal_legacy' and cfg['purpose']=='formal' and row['stage']=='formal','Not a formal legacy row'
 assert row['train_split']=='private_train' and row['evaluation_split']=='confirmation','Formal splits'
 p=os.environ.get('GOAL_FORMAL_AUTH')
 if not p:raise PermissionError('Formal run needs GOAL_FORMAL_AUTH (user approval record)')
 path=(GOAL/p).resolve()
 if path.parent!=(GOAL/'records').resolve() or not path.name.startswith('authorization_'):raise PermissionError('Authorization must be records/authorization_*.json')
 a=json.load(open(path))
 if a.get('approved_by')!='user' or a.get('formal') is not True:raise PermissionError('Authorization is not a user-approved formal record')
 if not any(row['run_id'].startswith(x) for x in a.get('run_id_prefixes',[])):raise PermissionError('run_id not covered by authorization')
 if row['run_id']!=cfg['run_id']:raise PermissionError('run_id mismatch')
 return dict(authorization=str(path.relative_to(GOAL)),authorization_sha256=sha(path))
def copy_lock(P,dry=False):
 """sha256 of the locked part of the copy (code, configs, data, records, source checks/ files); raises if any locked
 file differs from the copy manifests. Dry runs skip the private files (they may not be opened in dry mode)."""
 m=dict(json.load(open(GOAL/f'records/G3_legacy_copy_{P}.json'))['files'],**json.load(open(GOAL/f'records/G3_legacy_checks_{P}.json'))['files'])
 base=GOAL/'g3_legacy'/P;now={}
 for rel,h in m.items():
  if dry and Path(rel).name.startswith(('private_train','confirmation')):continue
  if rel.split('/')[0] in LOCKED_TOPS+('checks',):
   if sha(base/rel)!=h:raise RuntimeError('Legacy copy changed: '+rel)
   now[rel]=h
 return hashlib.sha256(json.dumps(now,sort_keys=True).encode()).hexdigest()
PRIVACY_KEYS={'sigma','epsilon_upper','accounting_receipt_path','accounting_receipt_sha256'}
OPTIONAL_PRIVACY_KEYS={'epsilon_target'}  # G4C: phases 3/6 carry epsilon_target; it may change only with the four keys above and must equal the receipt's
def check_changes(cfg,row,base):
 """G4: the row may differ from the original formal R13 config only in cfg['changed_keys'] (seed and run_id; G4-B rows
 also sigma, epsilon_upper and the receipt path/sha256). A changed budget needs a receipt inside the copy's checks/ whose
 sha256, sigma, epsilon (<= row) and fixed context (N, q, divisor, C, delta, steps) match the row. Runs before the hook."""
 ck=set(cfg.get('changed_keys',[]));src=Path(cfg['source_config'])
 if sha(src)!=cfg['source_config_sha256']:raise RuntimeError('Source config changed')
 orig=json.load(open(src));diff={k for k in set(orig)|set(row) if orig.get(k,'<missing>')!=row.get(k,'<missing>')}
 if not {'seed','run_id'}<=ck or ck-({'seed','run_id'}|PRIVACY_KEYS|OPTIONAL_PRIVACY_KEYS) or not diff<=ck:raise RuntimeError(f'Undeclared change: {sorted(diff-ck)} / {sorted(ck)}')
 if not ck&(PRIVACY_KEYS|OPTIONAL_PRIVACY_KEYS):return None
 if ck&PRIVACY_KEYS!=PRIVACY_KEYS:raise RuntimeError('Budget change must replace sigma, epsilon and receipt together')
 p=(base/row['accounting_receipt_path']).resolve()
 if not p.is_relative_to((base/'checks').resolve()) or sha(p)!=row['accounting_receipt_sha256']:raise RuntimeError('Receipt path/hash')
 r=json.load(open(p))
 if r['status']!='passed' or r['sigma']!=row['sigma'] or not r['epsilon_upper']<=row['epsilon_upper'] or r['verified_epsilon_upper']!=r['epsilon_upper']:raise RuntimeError('Receipt values')
 if any(r[k]!=row[k] for k in ('N','q','divisor','C','delta','steps')) or r['logical_updates']!=row['steps']:raise RuntimeError('Receipt context')
 if 'epsilon_target' in ck and row['epsilon_target']!=r['epsilon_target']:raise RuntimeError('epsilon_target differs from receipt')
 return dict(receipt=str(p.relative_to(base)),sigma=r['sigma'],epsilon_upper=r['epsilon_upper'])
def install_hook(P,rid,dry):
 base=(GOAL/'g3_legacy'/P).resolve();data_root=base/'data';folder=GOAL/'records/access';folder.mkdir(exist_ok=True)
 writable=(base/'results',base/'checks',folder.resolve(),(GOAL/'vendor').resolve())
 fd=os.open(folder/f'legacy_{"dry_" if dry else ""}{rid}_{os.getpid()}.jsonl',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);seen=set()
 def hook(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).absolute();mode=args[1];flags=args[2]
  write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
  if p.name.startswith(('private_train','confirmation')):
   if dry:raise PermissionError('Dry legacy run: private/confirmation data forbidden: '+str(p))
   if write or not p.resolve().is_relative_to(data_root):raise PermissionError('Legacy formal: private/confirmation read-only under the copy data/: '+str(p))
  if p.name=='explore_audit.json' or (p.suffix=='.parquet' and p.name.startswith('validation')):raise PermissionError('Forbidden exploration audit / validation parquet: '+str(p))
  if str(p).startswith('/home/ly/projects/'):
   r=p.resolve()
   if write and not any(r.is_relative_to(w) for w in writable):raise PermissionError('Legacy write outside results/checks: '+str(p))
   if not write and not r.is_relative_to(GOAL) and '/environment/' not in str(r):raise PermissionError('External project read denied: '+str(p))
   if (str(p),write) not in seen:seen.add((str(p),write));os.write(fd,(json.dumps(dict(time=time.time(),path=str(p),write=write))+'\n').encode())
 sys.addaudithook(hook)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--dry',action='store_true');ap.add_argument('--steps',type=int,default=5)
 a=ap.parse_args();a.dry=a.dry or os.environ.get('G3_LEGACY_DRY')=='1';cfg=json.load(open(a.config));P=cfg['phase'];module,job_name,lock_name=API[P];row=copy.deepcopy(cfg['row'])  # G3_LEGACY_DRY=1: queue test only
 if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','1','2','3'):raise RuntimeError('Exactly one of physical GPU 0-3 must be visible')
 auth=None if a.dry else authorize(cfg)
 base=GOAL/'g3_legacy'/P;lock=copy_lock(P,a.dry);budget=check_changes(cfg,row,base)  # G4: declared changes only
 if a.dry:  # the phase's own public check path
  if P in ('P15','P16'):row.update(stage='public',train_split='public_train',evaluation_split='public_select',check_only=True)
 install_hook(P,row['run_id'],a.dry)
 here=str(Path(__file__).resolve().parent)
 sys.path[:]=[str(base/'code')]+[p for p in sys.path if p not in ('',here)]
 sys.dont_write_bytecode=True;os.chdir(base)
 mod=importlib.import_module(module)
 if Path(mod.__file__).resolve().parent!=(base/'code').resolve():raise RuntimeError('Imported the wrong train module: '+mod.__file__)
 def job(stage,run_id,allow_check=False):
  if run_id!=row['run_id'] or stage!=row['stage']:raise ValueError('Not the G3 legacy job')
  return copy.deepcopy(row)
 def verify(*_,**__):return copy_lock(P,a.dry)
 setattr(mod,job_name,job);setattr(mod,lock_name,verify)
 if budget and P=='P16':
  # G4-B: the phase-16 engine compares sigma / epsilon_upper with its fixed epsilon~3 task table. Replace only those two:
  # sigma must equal the verified receipt's sigma; every other key is still checked by the ORIGINAL function.
  eng=importlib.import_module('phase16_engine');spec=importlib.import_module('phase16_spec');original=eng.validate_context
  if Path(eng.__file__).resolve().parent!=(base/'code').resolve():raise RuntimeError('Imported the wrong engine module')
  def validate_context(r):
   if r['sigma']!=budget['sigma'] or not budget['epsilon_upper']<=r['epsilon_upper']:raise ValueError('G4 budget mismatch')
   fixed=spec.TASKS[r['task']];return original(dict(r,sigma=fixed['sigma'],epsilon_upper=fixed['epsilon_upper']))
  eng.validate_context=validate_context
 print('G3_LEGACY',P,module,row['run_id'],'dry' if a.dry else 'formal','lock',lock[:12],'auth',auth and auth['authorization'],'budget',budget,flush=True)
 if P in ('P15','P16'):
  args=types.SimpleNamespace(stage=row['stage'],run_id=row['run_id'],check_mode='benchmark' if a.dry else None,check_output=str(base/'checks'/(row['run_id']+'_dry')) if a.dry else None)
 else:
  args=types.SimpleNamespace(stage=row['stage'],run_id=row['run_id'],smoke_output=str(base/'checks'/(row['run_id']+'_dry')) if a.dry else None,
   benchmark_records=2,smoke_refresh_every=None,benchmark_steps=a.steps if a.dry else 2,benchmark_mode=bool(a.dry))
 mod.run(args)
 if copy_lock(P,a.dry)!=lock:raise RuntimeError('Legacy copy changed during run')
 print('G3_LEGACY_COMPLETE',row['run_id'],flush=True)
if __name__=='__main__':main()
