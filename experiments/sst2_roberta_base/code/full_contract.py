"""Read-only release and authorization checks, usable without importing torch."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for piece in iter(lambda: handle.read(8 << 20), b''):
            h.update(piece)
    return h.hexdigest()


def release():
    record = read(ROOT / 'records/release.json')
    if record['status'] != 'public_checks_passed_pending_claude_review':
        raise RuntimeError('Release is not ready for review')
    for rel, digest in record['files'].items():
        if sha(ROOT / rel) != digest:
            raise RuntimeError('Released file changed: ' + rel)
    return record


def authorization(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT / 'records'):
        raise PermissionError('Authorization must be in this experiment records directory')
    release()
    auth = read(path)
    jobs = read(ROOT / 'configs/jobs.json')
    if auth['status'] != 'approved' or auth['reviewer'] != 'Claude' or not auth['approved_at'] or not auth['user_instruction']:
        raise PermissionError('Claude review and execution authorization are required')
    if auth['release_sha256'] != sha(ROOT / 'records/release.json'):
        raise PermissionError('Authorization is for a different release')
    if auth['run_ids'] != [j['run_id'] for j in jobs]:
        raise PermissionError('Authorization does not match the 20-run fixed matrix')
    if auth['allow_private_training'] is not True or auth['allow_final_glue_dev'] is not True:
        raise PermissionError('Formal training/final evaluation not authorized')
    if auth['gpu_ids'] != [0, 1, 2, 3]:
        raise PermissionError('This queue is fixed to the four approved physical cards')
    return auth


def formal_inputs(auth_path):
    auth = authorization(auth_path)
    source = read(ROOT / 'records/source_G9_data_lock.json')
    for name in ('private_full.json', 'glue_dev.json'):
        path = ROOT / 'data/formal' / name
        if sha(path) != source['files'][name]:
            raise RuntimeError('Formal input differs from G9: ' + name)
    return auth

