"""Sealed local inputs and references; reusable external environment is read-only."""
import json,time
from pathlib import Path
from settings import ROOT,read_json,sha
LOCK=ROOT/'configs/input_lock_phase15.json'
def input_files():
 paths=[]
 for folder in ('code','vendor','materials','data','records','runtime','checks/legacy'):
  paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
 for rel in ('configs/protocol.json','configs/jobs_phase15.json','configs/protocol_phase15.json','launch_phase15.sh',
             'design/phase15_source_design.md','design/phase15_changes.diff','checks/validation_phase15.json',
             'checks/input_audit_phase15.json','checks/environment_phase15.json','checks/backup_phase15.json','checks/accounting_PM256_phase15.json'):
  paths.append(ROOT/rel)
 return sorted(set(paths))
def seal():
 if LOCK.exists():raise RuntimeError('Never replace input lock')
 for p in input_files():
  if p.is_symlink() or p.stat().st_nlink!=1 or not p.resolve().is_relative_to(ROOT):raise RuntimeError('Nonindependent input '+str(p))
 backup=read_json(ROOT/'checks/backup_phase15.json')
 content=dict(status='sealed',phase=15,created_unix=time.time(),files={str(p.relative_to(ROOT)):sha(p) for p in input_files()},
  environment=read_json(Path(backup['backup_root'])/'environment_manifest.json'),external=read_json(ROOT/'records/reuse_sources_phase15.json')['external_files'])
 content['external'].update(read_json(ROOT/'checks/accounting_PM256_phase15.json')['source_sha256'])
 with LOCK.open('x') as f:json.dump(content,f,ensure_ascii=False,indent=2);f.write('\n')
 LOCK.chmod(0o444);return verify(full=True)
def verify(full=False):
 x=read_json(LOCK)
 if x['status']!='sealed' or x['phase']!=15 or set(x['files'])!={str(p.relative_to(ROOT)) for p in input_files()}:raise RuntimeError('Sealed input set changed')
 for rel,digest in x['files'].items():
  if sha(ROOT/rel)!=digest:raise RuntimeError('Input changed '+rel)
 for path,digest in x['environment'].items():
  if sha(path)!=digest:raise RuntimeError('Original user environment changed '+path)
 if full:
  for path,digest in x['external'].items():
   if sha(path)!=digest:raise RuntimeError('Historical reference changed '+path)
 return sha(LOCK)
