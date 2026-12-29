"""G9 data for MNLI (design doc section 14): the full MNLI training set as the private set and the official matched validation set as
the final evaluation set. User approval 2026-11-16 (records/authorization_20261116_G9_MNLI.json).
  python g9_prepare_mnli.py   -> data/g9/MNLI/roberta-base/{private_full.json, glue_dev.json}, data/g9/MNLI/lock.json
Raw files were copied by a shell step (data/g9/raw/mnli/copy_record.json). private_full = every official training row except rows that
are, or duplicate the premise-hypothesis text of, a record of this engine's public sets (public_basis, public_train, public_select,
explore_dev), and rows with an empty premise or hypothesis (the encoder rejects them). Rows sharing only a premise with a public record
stay (counted in the lock), as for SST-2. Encoding = phase16_mnli.encode, checked by re-encoding public_basis.
"""
from collections import Counter
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from settings import ROOT, OLD, dump, read_json, sha
from phase16_mnli import encode, norm, LABELS

RAW = ROOT / 'data/g9/raw/mnli'; OUT = ROOT / 'data/g9/MNLI'
PUBLIC = {s: ROOT / f'data/MNLI/roberta-base/{s}.json' for s in ('public_basis', 'public_train', 'public_select')}; PUBLIC['explore_dev'] = ROOT / 'data/phase20/MNLI/explore_dev.json'


def run():
    (OUT / 'roberta-base').mkdir(parents=True, exist_ok=False); rec = read_json(RAW / 'copy_record.json')
    for f, h in rec['files'].items():
        if sha(RAW / f) != h:
            raise RuntimeError('Raw copy changed ' + f)
    train = pq.read_table(RAW / 'train-00000-of-00001.parquet').to_pylist(); val = pq.read_table(RAW / 'validation_matched-00000-of-00001.parquet').to_pylist()
    if len(train) != 392702 or len(val) != 9815:
        raise RuntimeError('Official row count differs')
    tok = AutoTokenizer.from_pretrained(str(OLD / 'pretrained_model'), local_files_only=True, use_fast=True)
    pub = {s: read_json(p) for s, p in PUBLIC.items()}; by_idx = {int(r['idx']): r for r in train}
    for r in pub['public_basis']:   # the encoder and the label order reproduce the stored public records
        src = by_idx[r['source']['idx']]; again = encode(tok, src['premise'], src['hypothesis'], LABELS[src['label']], r['id'], 'train')
        if again['input_ids'] != r['input_ids'] or again['label'] != r['label'] or again['verbalizer_ids'] != r['verbalizer_ids']:
            raise RuntimeError('Encoder does not reproduce public_basis')
    pair = lambda p, h: norm(p) + '\n' + norm(h)
    pub_ids = {r['id'] for rows in pub.values() for r in rows}; pub_pair = {pair(r['premise'], r['hypothesis']) for rows in pub.values() for r in rows}
    pub_premise = {norm(r['premise']) for rows in pub.values() for r in rows}; assert all(i.split(':')[1] == 'train' for i in pub_ids)
    excluded = Counter(); rows = []
    for r in train:
        rid = f'MNLI:train:{int(r["idx"])}'
        reason = ('public_record' if rid in pub_ids else 'empty_premise_or_hypothesis' if not norm(r['premise']) or not norm(r['hypothesis'])
                  else 'public_pair_duplicate' if pair(r['premise'], r['hypothesis']) in pub_pair else None)
        if reason:
            excluded[reason] += 1; continue
        rows.append(encode(tok, r['premise'], r['hypothesis'], LABELS[r['label']], rid, 'train'))
    dev = [encode(tok, r['premise'], r['hypothesis'], LABELS[r['label']], f'MNLI:validation_matched:{int(r["idx"])}', 'validation_matched') for r in val]
    ids = {r['id'] for r in rows}; assert len(ids) == len(rows) and not ids & pub_ids and not {pair(r['premise'], r['hypothesis']) for r in rows} & pub_pair   # privacy / isolation invariant
    assert excluded['public_record'] == len(pub_ids) and len(rows) + sum(excluded.values()) == 392702
    dump(OUT / 'roberta-base/private_full.json', rows); dump(OUT / 'roberta-base/glue_dev.json', dev); L = [sum(r['attention_mask']) for r in rows]
    dump(OUT / 'lock.json', dict(status='passed', task='MNLI', official_train_rows=392702, private_full=len(rows), excluded=dict(excluded), public_sets={s: len(v) for s, v in pub.items()},
                                 class_balance=dict(Counter(r['label'] for r in rows)), glue_dev=len(dev), glue_dev_split='validation_matched', glue_dev_class_balance=dict(Counter(r['label'] for r in dev)),
                                 rows_sharing_a_premise_with_a_public_record=sum(norm(r['premise']) in pub_premise for r in rows), tokens_mean=sum(L) / len(L), tokens_max=max(L),
                                 truncated=sum(r['sentence_tokens_kept'] != r['sentence_tokens_before_truncation'] for r in rows), raw=rec['files'], public_files={s: sha(p) for s, p in PUBLIC.items()},
                                 files={f: sha(OUT / 'roberta-base' / f) for f in ('private_full.json', 'glue_dev.json')}))
    print('G9_MNLI_READY', len(rows), dict(excluded), flush=True)


if __name__ == '__main__':
    run()
