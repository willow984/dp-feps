"""Phase 18 inputs: E2E (split by MR) and PubMed continuation (same document IDs).

Reads only public benchmark text and the GPT-2 tokenizer. No model weights,
gradients or scores. Refuses to overwrite existing outputs.
"""
import csv, hashlib, json, os, sys, time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
EOS = 50256
MAX_LENGTH = 256  # sanity cap only; no record is truncated (design said 128; 2 test refs exceed it)
PUBMED_TARGETS = 127
COUNTS = (('private_train', 1024), ('public_basis', 64), ('public_train', 1024), ('public_select', 256))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def key(domain, text):
    return hashlib.sha256((domain + text).encode('utf-8')).hexdigest()


def write(path, value):
    path = ROOT / path
    if path.exists():
        raise RuntimeError('Refusing overwrite ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + '\n')
    return sha(path)


def e2e_record(tok, mr, ref, rid):
    prompt = tok.encode(mr.strip() + ' ||', add_special_tokens=False)
    target = tok.encode(' ' + ref.strip(), add_special_tokens=False) + [EOS]
    ids = prompt + target
    return dict(task='E2E', id=rid, mr=mr.strip(), ref=ref.strip(), input_ids=ids, target_start=len(prompt),
                truncated=False), len(ids) > MAX_LENGTH


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'materials/models/gpt2'), local_files_only=True)
    if tok.eos_token_id != EOS or len(tok) != 50257:
        raise RuntimeError('Unexpected GPT-2 tokenizer')
    files, report = {}, dict(started_unix=time.time())
    # ---------------- E2E ----------------
    raw = ROOT / 'materials/e2e'
    expected = {l.split()[1]: l.split()[0] for l in (raw / 'SHA256SUMS').read_text().splitlines()}
    for name, h in expected.items():
        if sha(raw / name) != h:
            raise RuntimeError('E2E raw file changed ' + name)
    read = lambda n: list(csv.DictReader((raw / n).open(encoding='utf-8')))
    train, dev, test = read('trainset.csv'), read('devset.csv'), read('testset_w_refs.csv')
    if (len(train), len(dev), len(test)) != (42061, 4672, 4693):
        raise RuntimeError('E2E row counts differ')
    held = {r['mr'].strip() for r in dev} | {r['mr'].strip() for r in test}
    by_mr = {}
    for r in train:
        by_mr.setdefault(r['mr'].strip(), []).append(r['ref'].strip())
    removed = sorted(m for m in by_mr if m in held)
    usable = sorted((m for m in by_mr if m not in held), key=lambda m: key('20261025-e2e-split-v1:', m))
    need = sum(c for _, c in COUNTS)
    if len(usable) < need:
        raise RuntimeError('Not enough unique train MRs')
    cursor, truncated = 0, 0
    for split, count in COUNTS:
        rows = []
        for i, mr in enumerate(usable[cursor:cursor + count]):
            ref = min(by_mr[mr], key=lambda x: key('20261025-e2e-ref-v1:', mr + '\t' + x))
            rec, over = e2e_record(tok, mr, ref, f'e2e:{split}:{i:04d}')
            truncated += over; rows.append(rec)
        cursor += count
        files[f'data/E2E/{split}.json'] = write(f'data/E2E/{split}.json', rows)
    test_pairs, test_mrs = [], {}
    for i, r in enumerate(test):
        rec, over = e2e_record(tok, r['mr'], r['ref'], f'e2e:test:{i:04d}')
        truncated += over; test_pairs.append(rec)
        test_mrs.setdefault(r['mr'].strip(), []).append(r['ref'].strip())
    mrs = [dict(id=f'e2e:test_mr:{i:03d}', mr=m, refs=refs, prompt_ids=tok.encode(m + ' ||', add_special_tokens=False))
           for i, (m, refs) in enumerate(test_mrs.items())]
    if len(mrs) != 630 or truncated:
        raise RuntimeError(f'Test MR count {len(mrs)} or truncation {truncated}')
    files['data/E2E/confirmation.json'] = write('data/E2E/confirmation.json', test_pairs)
    files['data/E2E/test_mrs.json'] = write('data/E2E/test_mrs.json', mrs)
    report['E2E'] = dict(raw_commit=(raw / 'COMMIT').read_text().strip(), raw_sha256=expected,
                         train_unique_mrs=len(by_mr), removed_train_mrs_seen_in_dev_or_test=len(removed),
                         usable_train_mrs=len(usable), split_counts=dict(COUNTS), test_pairs=len(test_pairs),
                         test_mrs=len(mrs), truncated_records=truncated,
                         max_length=max(len(r['input_ids']) for r in test_pairs))
    # ---------------- PubMed continuation ----------------
    sys.path.insert(0, str(ROOT / 'materials/pubmed'))
    import pubmed_materials as pm
    texts = pm.load_texts(ROOT / 'materials/pubmed')
    manifest = json.loads((ROOT / 'data/common_manifest.json').read_text())['common_id_splits']
    short, prefixes, seen = 0, {}, {}
    for split in ('public_basis', 'public_train', 'public_select', 'private_train', 'confirmation'):
        ids = manifest[split]['ids']
        if len(ids) != manifest[split]['count']:
            raise RuntimeError('Manifest count mismatch')
        rows = []
        for doc in ids:
            t = tok.encode(texts[doc]['text'], add_special_tokens=False)[:PUBMED_TARGETS]
            short += len(t) < PUBMED_TARGETS
            if len(t) < 19:
                raise RuntimeError('Document too short ' + doc)
            h = hashlib.sha256(json.dumps(t).encode()).hexdigest()
            if h in prefixes and prefixes[h] != split:
                raise RuntimeError('Identical GPT-2 prefix across splits')
            prefixes[h] = split; seen[doc] = split
            rows.append(dict(task='PMC', id=doc, input_ids=[EOS] + t))
        files[f'data/PMC/{split}.json'] = write(f'data/PMC/{split}.json', rows)
    report['PMC'] = dict(documents=len(seen), shorter_than_127_tokens=short, targets_per_document_max=PUBMED_TARGETS,
                         abstracts_sha256=sha(ROOT / 'materials/pubmed/abstracts.jsonl'),
                         common_manifest_sha256=sha(ROOT / 'data/common_manifest.json'))
    model_files = {p.name: sha(p) for p in sorted((ROOT / 'materials/models/gpt2').iterdir()) if p.is_file()}
    lock = dict(status='complete', phase=18, files=files, model_files=model_files,
                gpt2_revision='607a30d783dfa663caf39e06633721c8d4cfcd7e', report=report, created_unix=time.time())
    write('records/input_lock_phase18.json', lock)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
