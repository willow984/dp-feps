"""Public 3GPP data. Restore source documents using G15 tgpp_texts."""
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from g16_common import EOS, ROOT, SPLITS, data_path, dump, model_path, read_json

SOURCE = ROOT.parent / 'dpgrape_g10_threshold_extension_20261113/downloads/N15'


def load(model, split):
    assert split in SPLITS, split
    return read_json(data_path(model) / f'{split}.json')


def tgpp_texts(rows):
    wanted = defaultdict(dict)
    for row in rows:
        _, identifier, shard, index = row['id'].rsplit('/', 3)
        wanted[shard][int(index)] = (identifier, row['id'])
    texts, offset = {}, 0
    for path in sorted(SOURCE.glob('tcc_*.parquet')):
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(group).num_rows
            entries = sorted((i, v) for i, v in wanted[path.stem].items() if offset <= i < end)
            if entries:
                table = parquet.read_row_group(group, columns=['identifier', 'collection', 'license', 'language', 'text'])
                for (_, (identifier, rid)), row in zip(entries, table.take([i - offset for i, _ in entries]).to_pylist()):
                    if (row['identifier'].strip(), row['collection'], row['license'], row['language']) != (
                            identifier, '3GPP-TSG', '3GPP TDoc (free redistribution)', 'English'):
                        raise ValueError(f'Source row does not match {rid}')
                    texts[rid] = ' '.join(row['text'].split())
            offset = end
    if len(texts) != len(rows):
        raise ValueError(f'Found {len(texts)} of {len(rows)} public 3GPP source rows')
    return texts


def prepare():
    splits = {s: load('rb', s) for s in SPLITS}
    rows = [r for records in splits.values() for r in records]
    assert len({r['id'] for r in rows}) == len(rows)
    texts = tgpp_texts(rows)
    rb = AutoTokenizer.from_pretrained(model_path('rb'), local_files_only=True)
    gpt = AutoTokenizer.from_pretrained(model_path('gpt2'), local_files_only=True)
    masks = Counter()
    for split, records in splits.items():
        converted = []
        if len(records) != SPLITS[split]:
            raise ValueError(f'{split}: {len(records)} records')
        for r in records:
            text = texts[r['id']]
            restored = list(r['input_ids'])
            if not (len(restored) == len(r['attention_mask']) == 128
                    and len(r['masked_positions']) == len(r['targets']) == r['loss_divisor'] == 19):
                raise ValueError(f'Invalid MLM layout for {r["id"]}')
            for pos, target in zip(r['masked_positions'], r['targets']):
                masks[restored[pos]] += 1
                restored[pos] = target
            expected = rb(text, truncation=True, padding='max_length', max_length=128)
            if expected['input_ids'] != restored or expected['attention_mask'] != r['attention_mask']:
                raise ValueError(f'Original 3GPP text does not reproduce {r["id"]}')
            ids = [gpt.eos_token_id] + gpt.encode(text, add_special_tokens=False)[:127]
            if len(ids) != 128 or ids[0] != EOS:
                raise ValueError(f'{r["id"]}: expected 127 next-token targets')
            converted.append(dict(task='TGPP', id=r['id'], input_ids=ids))
        path = data_path('gpt2') / f'{split}.json'
        if not path.exists():
            dump(path, converted)
        if load('gpt2', split) != converted:
            raise ValueError(f'{split}: saved GPT-2 records differ from source encodings')
        print(split, len(records), 'matching identifiers and original texts', flush=True)
    if masks != {rb.mask_token_id: 19 * len(rows)}:
        raise ValueError(f'Unexpected masked-position inputs: {masks}')
    print(dict(mask_token_id=rb.mask_token_id, mask_positions=sum(masks.values()), explore_dev_targets=len(splits['explore_dev']) * 19))


if __name__ == '__main__':
    prepare()
