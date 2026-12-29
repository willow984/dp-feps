"""G9 data (notes/G9_完整训练集上的H32_SST2先行_20261115.md, section 3): the full SST-2 training set as the private set, and the
official GLUE validation set as the final evaluation set. User approval 2026-11-15 (records/authorization_20261115_G9_SST2.json).
  python g9_prepare.py   -> data/g9/SST2/roberta-base/{private_full.json, glue_dev.json}, data/g9/SST2/lock.json
Raw files and the Stanford sentence trees were copied by a shell step (data/g9/raw/copy_record.json has the source hashes).
private_full = every official training row except the rows that are, or duplicate the text of, a record of this engine's public sets
(public_basis, public_train, public_select, explore_dev). Phrases of the same original sentence as a public record stay in private_full
(their number is in the lock): removing them leaves 33,868 rows (first build, kept in data/g9/SST2_strict_family_unused), half of the
training set of Li et al. 2022; the final evaluation set (official validation) is not affected by this choice.
Encoding = classification.encode, the function that produced the public sets (checked by re-encoding public_basis).
"""
from collections import Counter, defaultdict
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from settings import ROOT, OLD, dump, read_json, sha
from classification import encode, validate_record
from prepare_sst2 import norm, key, tree_phrases

RAW = ROOT / 'data/g9/raw'; OUT = ROOT / 'data/g9/SST2'
PUBLIC = {s: ROOT / f'data/SST2/roberta-base/{s}.json' for s in ('public_basis', 'public_train', 'public_select')}; PUBLIC['explore_dev'] = ROOT / 'data/phase20/SST2/explore_dev.json'


def run():
    (OUT / 'roberta-base').mkdir(parents=True, exist_ok=False); rec = read_json(RAW / 'copy_record.json')
    for f, h in rec['files'].items():
        if sha(RAW / f) != h:
            raise RuntimeError('Raw copy changed ' + f)
    parents = defaultdict(set)
    for split in ('train', 'dev', 'test'):
        for line in (RAW / f'stanford_original/{split}.txt').read_text().splitlines():
            full, phrases = tree_phrases(line); p = 'stanford:' + key(full)
            for ph in phrases:
                parents[ph].add(p)
    train = pq.read_table(RAW / 'sst2/train-00000-of-00001.parquet').to_pylist(); val = pq.read_table(RAW / 'sst2/validation-00000-of-00001.parquet').to_pylist()
    if len(train) != 67349 or len(val) != 872:
        raise RuntimeError('Official row count differs')
    tok = AutoTokenizer.from_pretrained(str(OLD / 'pretrained_model'), local_files_only=True, use_fast=True)
    pub = {s: read_json(p) for s, p in PUBLIC.items()}; by_idx = {int(r['idx']): r for r in train}
    for r in pub['public_basis']:   # the encoder reproduces the stored public records
        src = by_idx[r['source']['idx']]; again = encode(tok, src['sentence'], src['label'], r['id'], 'train', r['group_ids'])
        if again['input_ids'] != r['input_ids'] or again['verbalizer_ids'] != r['verbalizer_ids'] or again['mask_position'] != r['mask_position']:
            raise RuntimeError('Encoder does not reproduce public_basis')
    pub_ids = {r['id'] for rows in pub.values() for r in rows}; pub_text = {norm(r['source_text']) for rows in pub.values() for r in rows}
    pub_parent = {g for rows in pub.values() for r in rows for g in r['group_ids']}; assert all(i.split(':')[1] == 'train' for i in pub_ids)
    excluded = Counter(); rows = []
    for r in train:
        rid = f'SST2:train:{int(r["idx"])}'; text = norm(r['sentence']); ps = parents.get(text, set())
        reason = 'public_record' if rid in pub_ids else 'public_text_duplicate' if text in pub_text else None
        if reason:
            excluded[reason] += 1; continue
        rows.append(validate_record(encode(tok, r['sentence'], r['label'], rid, 'train', sorted(ps))))
    dev = [validate_record(encode(tok, r['sentence'], r['label'], f'SST2:validation:{int(r["idx"])}', 'validation', sorted(parents.get(norm(r['sentence']), set())))) for r in val]
    ids = {r['id'] for r in rows}; assert len(ids) == len(rows) and not ids & pub_ids and not {norm(r['source_text']) for r in rows} & pub_text   # privacy / isolation invariant
    assert excluded['public_record'] == len(pub_ids) and len(rows) + sum(excluded.values()) == 67349
    dump(OUT / 'roberta-base/private_full.json', rows); dump(OUT / 'roberta-base/glue_dev.json', dev)
    L = [sum(r['attention_mask']) for r in rows]
    dump(OUT / 'lock.json', dict(status='passed', task='SST2', official_train_rows=67349, private_full=len(rows), excluded=dict(excluded), public_sets={s: len(v) for s, v in pub.items()},
                                 class_balance=dict(Counter(r['label'] for r in rows)), glue_dev=len(dev), glue_dev_class_balance=dict(Counter(r['label'] for r in dev)),
                                 rows_without_original_sentence=sum(not r['group_ids'] for r in rows), rows_sharing_a_sentence_with_a_public_record=sum(bool(set(r['group_ids']) & pub_parent) for r in rows), tokens_mean=sum(L) / len(L), tokens_max=max(L), truncated=sum(r['sentence_tokens_kept'] < r['sentence_tokens_before_truncation'] for r in rows),
                                 raw=rec['files'], public_files={s: sha(p) for s, p in PUBLIC.items()},
                                 files={f: sha(OUT / 'roberta-base' / f) for f in ('private_full.json', 'glue_dev.json')},
                                 note='Rows of official validation / test sentence families are kept in private_full, as in standard GLUE training (Li et al. 2022).'))
    print('G9_SST2_READY', len(rows), dict(excluded), flush=True)


if __name__ == '__main__':
    run()
