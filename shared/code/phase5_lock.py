"""Static input lock; public choice creates a separate immutable output lock."""
from pathlib import Path
import time,json
from settings import ROOT,sha,read_json
PROOFS=('checks/backup_phase5.json','checks/data_recheck_SST2_phase5.json',
    'checks/accounting_SST2_phase5.json','checks/validation_phase5.json','runtime/python.txt')
def input_paths(root=ROOT):
    root=Path(root).resolve();paths=[root/n for n in PROOFS]+[root/'launch_phase5.sh']
    for folder in ('code','vendor','materials','data','configs','records','design'):
        paths.extend(p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
            and p.suffix!='.pyc' and not p.name.startswith('input_lock_phase5'))
    return sorted(set(paths))
def seal(root=ROOT):
    root=Path(root).resolve();target=root/'configs/input_lock_phase5.json'
    if target.exists():raise RuntimeError('Refuse to replace stage-five input lock')
    for p in input_paths(root):
        if p.is_symlink() or not p.is_file() or p.stat().st_nlink!=1 or not p.resolve().is_relative_to(root):raise RuntimeError('Linked input: '+str(p))
    proof=read_json(root/'checks/validation_phase5.json')
    value=dict(version='round18_phase5_immutable_inputs_v1',authorized_phase=5,created_unix=time.time(),
        files={p.relative_to(root).as_posix():sha(p) for p in input_paths(root)},
        environment_files=proof['environment_files'],external_prior_files=proof['external_prior_files'])
    with target.open('x') as f:f.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    target.chmod(0o444);return sha(target)
def verify(root=ROOT):
    root=Path(root).resolve();target=root/'configs/input_lock_phase5.json';value=read_json(target)
    if value['authorized_phase']!=5 or set(value['files'])!={p.relative_to(root).as_posix() for p in input_paths(root)}:
        raise RuntimeError('Stage-five input set changed')
    for relative,digest in value['files'].items():
        path=root/relative;p=Path(relative)
        if p.is_absolute() or '..' in p.parts or path.is_symlink() or not path.resolve().is_relative_to(root) or sha(path)!=digest:
            raise RuntimeError('Stage-five input changed: '+relative)
    for absolute,digest in {**value['environment_files'],**value['external_prior_files']}.items():
        if sha(absolute)!=digest:raise RuntimeError('Protected prior/environment changed: '+absolute)
    return sha(target)
