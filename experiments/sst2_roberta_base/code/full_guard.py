import os
from pathlib import Path
import sys
import json
import time
from phase20_safety import install


def public(label):
    def guard(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            name = Path(os.fsdecode(args[0])).name
            if name.startswith(('private_train', 'private_full', 'confirmation', 'glue_dev', 'explore_audit')):
                raise PermissionError('Public test cannot read: ' + name)
    sys.addaudithook(guard)
    return install(label)


def formal(label):
    root = Path(__file__).resolve().parents[1]
    allowed = {root / 'data/formal/private_full.json', root / 'data/formal/glue_dev.json'}
    folder = root / 'records/access'
    folder.mkdir(exist_ok=True)
    fd = os.open(folder / f'{label}_{os.getpid()}.jsonl', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    seen = set()
    def guard(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).absolute()
        mode, flags = args[1:3]
        write = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
        if p.name.startswith(('private_train', 'private_full', 'confirmation', 'glue_dev', 'explore_audit')) and p not in allowed:
            raise PermissionError('Formal run accessed a different private split: ' + str(p))
        if p in allowed and write:
            raise PermissionError('Formal inputs are read-only')
        if str(p).startswith('/home/ly/projects/'):
            if write and not p.is_relative_to(root):
                raise PermissionError('Write outside this experiment')
            if not write and not p.is_relative_to(root) and '/environment/' not in str(p):
                raise PermissionError('Use copied inputs only')
            if (str(p), write) not in seen:
                seen.add((str(p), write))
                os.write(fd, (json.dumps(dict(path=str(p), write=write, time=time.time())) + '\n').encode())
    sys.addaudithook(guard)
    import torch
    if os.environ['CUDA_VISIBLE_DEVICES'] not in ('0', '1', '2', '3') or torch.cuda.device_count() != 1:
        raise RuntimeError('One approved physical GPU per process is required')
    torch.cuda.set_per_process_memory_fraction(min(1., 24 * 2**30 / torch.cuda.get_device_properties(0).total_memory))


