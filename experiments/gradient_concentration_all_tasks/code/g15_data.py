"""G15 data: public_basis / public_select for every (task, model) the measurement needs. Public splits only.
  copied:  PM roberta-base (phase 23; reproduction check only)
           TGPP roberta-base (G10 train60, the split the 3GPP training runs used) -> roberta-base and roberta-large (same tokenizer)
           SST2 / MNLI roberta-base (G7 engine; the public splits of the G9 full-data runs) -> roberta-base and roberta-large
           SST2 / MNLI gpt2 (G14; same record ids as RoBERTa)
  built:   SST2 / MNLI bert-base-uncased: classification.encode / phase16_mnli.encode with the BERT tokenizer (same ids, same texts)
           SST2 / MNLI qwen2.5-1.5b: the G14 GPT-2 templates with the Qwen tokenizer (label word after the prompt)
           TGPP bert / gpt2 / qwen: the original public source text matched by record id;
             BERT: [CLS] + 126 tokens + [SEP], 19 masked positions (as the BERT PubMed records), chosen by a seed from the record id;
             causal: <|endoftext|> + up to 127 tokens, next-token loss.
  python g15_data.py"""
import hashlib, json, random, shutil, sys
from collections import defaultdict
import pyarrow.parquet as pq
from g15_common import ROOT, DG, P23, G7E, G10T, G14, MODEL_PATH, SPLITS, dump, public
sys.path.insert(0, str(P23 / 'code'))
import settings  # noqa: F401,E402  (vendor paths, offline env)
import classification, phase16_mnli  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

MAX = 128
WORDS = {'SST2': (' terrible', ' great'), 'MNLI': (' Yes', ' Maybe', ' No')}   # G14 g14_data.WORDS
MNLI_LABELS = ('entailment', 'neutral', 'contradiction')


def copy(src_dir, task, model):
    for s in SPLITS:
        dst = ROOT / 'data' / task / model / f'{s}.json'; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_dir / f'{s}.json', dst)


def read(src_dir, s):
    assert s in SPLITS, s
    return json.loads((src_dir / f'{s}.json').read_text())


def tok(model):
    return AutoTokenizer.from_pretrained(str(MODEL_PATH[model]), local_files_only=True)


def causal_label_ids(t, task):     # G14 g14_data.label_ids
    ids = [t.encode(w, add_special_tokens=False) for w in WORDS[task]]
    assert all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == len(ids), (task, ids)
    return [x[0] for x in ids]


def causal_sst2(t, text, label, rid):     # G14 g14_data.encode_sst2
    suffix = t.encode(' It was', add_special_tokens=False); sent = t.encode(text.strip(), add_special_tokens=False)
    return dict(task='SST2', id=rid, input_ids=sent[:MAX - len(suffix)] + suffix, label=int(label))


def causal_mnli(t, premise, hypothesis, semantic, rid):     # G14 g14_data.encode_mnli
    a = t.encode(premise.strip(), add_special_tokens=False); b = t.encode(' Question: ' + hypothesis.strip(), add_special_tokens=False)
    end = t.encode(' Answer:', add_special_tokens=False)
    ka, kb = len(a), len(b)
    while ka + kb > MAX - len(end):
        if ka >= kb:
            ka -= 1
        else:
            kb -= 1
    return dict(task='MNLI', id=rid, input_ids=a[:ka] + b[:kb] + end, label=MNLI_LABELS.index(semantic))


def tgpp_texts(rows):
    source = DG / 'dpgrape_g10_threshold_extension_20261113/downloads/N15'
    wanted = defaultdict(dict)
    for row in rows:
        _, ident, stem, index = row['id'].rsplit('/', 3)
        wanted[stem][int(index)] = (ident, row['id'])
    texts = {}
    offset = 0
    for path in sorted(source.glob('tcc_*.parquet')):
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(group).num_rows
            entries = sorted((i, v) for i, v in wanted[path.stem].items() if offset <= i < end)
            if entries:
                table = parquet.read_row_group(group, columns=['identifier', 'collection', 'license', 'language', 'text'])
                selected = table.take([i - offset for i, _ in entries]).to_pylist()
                for (_, (ident, rid)), row in zip(entries, selected):
                    if (row['identifier'].strip(), row['collection'], row['license'], row['language']) != (
                            ident, '3GPP-TSG', '3GPP TDoc (free redistribution)', 'English'):
                        raise ValueError(f'Source row does not match {rid}')
                    texts[rid] = ' '.join(row['text'].split())
            offset = end
    if len(texts) != len(rows):
        raise ValueError(f'Found {len(texts)} of {len(rows)} public 3GPP source rows')
    return texts


def main():
    copy(P23 / 'data/roberta-base', 'PM', 'roberta-base')
    for m in ('roberta-base', 'roberta-large'):
        copy(G10T / 'data/TGPP/roberta-base', 'TGPP', m)
        for task in ('SST2', 'MNLI'):
            copy(G7E / f'data/{task}/roberta-base', task, m)
    for task in ('SST2', 'MNLI'):
        copy(G14 / f'data/{task}', task, 'gpt2')

    btok, qtok, gtok, rtok = tok('bert-base-uncased'), tok('qwen2.5-1.5b'), tok('gpt2'), tok('roberta-base')
    labels = {task: causal_label_ids(qtok, task) for task in ('SST2', 'MNLI')}
    tgpp = {s: read(G10T / 'data/TGPP/roberta-base', s) for s in SPLITS}
    texts = tgpp_texts([r for rows in tgpp.values() for r in rows])
    for s in SPLITS:
        sst = read(G7E / 'data/SST2/roberta-base', s); mnli = read(G7E / 'data/MNLI/roberta-base', s)
        dump(ROOT / f'data/SST2/bert-base-uncased/{s}.json', [classification.encode(btok, r['source_text'], r['label'], r['id'], s) for r in sst])
        dump(ROOT / f'data/SST2/qwen2.5-1.5b/{s}.json', [dict(causal_sst2(qtok, r['source_text'], r['label'], r['id']), label_ids=labels['SST2']) for r in sst])
        bm, qm = [], []
        for r in mnli:
            premise, hypothesis = r['source_text'].split('\n', 1)
            bm.append(phase16_mnli.encode(btok, premise, hypothesis, r['semantic_label'], r['id'], s))
            qm.append(dict(causal_mnli(qtok, premise, hypothesis, r['semantic_label'], r['id']), label_ids=labels['MNLI']))
        dump(ROOT / f'data/MNLI/bert-base-uncased/{s}.json', bm)
        dump(ROOT / f'data/MNLI/qwen2.5-1.5b/{s}.json', qm)

        bt, gt, qt = [], [], []
        for r in tgpp[s]:
            text = texts[r['id']]
            restored = list(r['input_ids'])
            for pos, target in zip(r['masked_positions'], r['targets']):
                restored[pos] = target
            if rtok.encode(text, truncation=True, max_length=MAX) != restored:
                raise ValueError(f'Original 3GPP text does not reproduce the input of {r["id"]}')
            body = btok.encode(text, add_special_tokens=False)[:MAX - 2]
            ids = [btok.cls_token_id] + body + [btok.sep_token_id]; n = len(ids)
            rng = random.Random(int(hashlib.sha256(r['id'].encode()).hexdigest()[:16], 16))
            pos = sorted(rng.sample(range(1, n - 1), 19))
            targets = [ids[p] for p in pos]
            for p in pos:
                ids[p] = btok.mask_token_id
            bt.append(dict(id=r['id'], unpadded_length=n, input_ids=ids + [btok.pad_token_id] * (MAX - n),
                           attention_mask=[1] * n + [0] * (MAX - n), masked_positions=pos, targets=targets, loss_divisor=19))
            gt.append(dict(task='TGPP', id=r['id'], input_ids=[gtok.eos_token_id] + gtok.encode(text, add_special_tokens=False)[:MAX - 1]))
            qt.append(dict(task='TGPP', id=r['id'], input_ids=[151643] + qtok.encode(text, add_special_tokens=False)[:MAX - 1]))
        dump(ROOT / f'data/TGPP/bert-base-uncased/{s}.json', bt)
        dump(ROOT / f'data/TGPP/gpt2/{s}.json', gt)
        dump(ROOT / f'data/TGPP/qwen2.5-1.5b/{s}.json', qt)
    for task, models in [('PM', ('roberta-base',))] + [(t, MODEL_PATH) for t in ('TGPP', 'SST2', 'MNLI')]:
        for model in models:
            for split in SPLITS:
                rows = public(task, model, split)
                lengths = [sum(r['attention_mask']) if 'attention_mask' in r else len(r['input_ids']) for r in rows]
                print(task, model, split, len(rows), 'mean tokens', round(sum(lengths) / len(rows), 1))


if __name__ == '__main__':
    main()
