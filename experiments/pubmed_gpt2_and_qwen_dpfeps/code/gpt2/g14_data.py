"""G14 data. GPT-2 is a causal model, so the label word of SST-2 / MNLI is the token that follows the prompt (no mask).
  SST-2:  "<sentence> It was"                              -> " terrible" / " great"         (Li et al. 2022 template, label at the end)
  MNLI:   "<premise> Question: <hypothesis> Answer:"       -> " Yes" / " Maybe" / " No"      (entailment / neutral / contradiction)
  PMC:    G12 records (leading <|endoftext|> + up to 127 tokens; one private record has 125), next-token loss on the record's own
          tokens; shorter records are right-padded in a batch and the padding is masked (g14_model.record_loss).
At most 128 tokens per record (as RoBERTa); SST-2 truncates the sentence, MNLI truncates premise / hypothesis longest-first.

  python g14_data.py public    -> data/{SST2,MNLI}/{public_basis,public_train,public_select,explore_dev}.json (from the stored public texts)
  python g14_data.py private   -> data/{SST2,MNLI}/{private_full,glue_dev}.json and data/{SST2,MNLI}/lock.json
                                  (reads the official training rows; refuses unless records/authorization_g14.json lists the task
                                  under build_private, written after the user's approval)
The private set is the official training set minus the rows that are, or duplicate the text of, a public record (same rule as G9),
so N must equal the RoBERTa N (64,005 / 388,716) on which sigma was computed.
"""
import sys, unicodedata
from collections import Counter
from g14_common import ROOT, SOURCE, EOS, read_json, dump, sha, tokenizer

MAX = 128
WORDS = {'SST2': (' terrible', ' great'), 'MNLI': (' Yes', ' Maybe', ' No')}
MNLI_LABELS = ('entailment', 'neutral', 'contradiction')
PUBLIC = ('public_basis', 'public_train', 'public_select', 'explore_dev')
RESTRICTED = {'private_full', 'private_train', 'confirmation', 'glue_dev'}   # read only by authorised runs (g14_train.run)
SRC = ROOT / 'data/public_src'; RAW = ROOT / 'data/raw'


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def label_ids(tok, task):
    ids = [tok.encode(w) for w in WORDS[task]]
    assert all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == len(ids)
    return [x[0] for x in ids]


def encode_sst2(tok, text, label, rid):
    suffix = tok.encode(' It was'); sent = tok.encode(text.strip())
    ids = sent[:MAX - len(suffix)] + suffix
    return dict(task='SST2', id=rid, input_ids=ids, label=int(label), truncated=len(sent) > MAX - len(suffix))


def encode_mnli(tok, premise, hypothesis, semantic, rid):
    a = tok.encode(premise.strip()); b = tok.encode(' Question: ' + hypothesis.strip()); end = tok.encode(' Answer:')
    ka, kb = len(a), len(b); budget = MAX - len(end)
    while ka + kb > budget:   # longest-first pair truncation
        if ka >= kb:
            ka -= 1
        else:
            kb -= 1
    ids = a[:ka] + b[:kb] + end
    return dict(task='MNLI', id=rid, input_ids=ids, label=MNLI_LABELS.index(semantic), truncated=(ka, kb) != (len(a), len(b)))


def public_splits(task):
    return PUBLIC[:3] if task == 'PMC' else PUBLIC


def check(rows, task):
    for r in rows:
        assert r['task'] == task and 0 < len(r['input_ids']) <= MAX and EOS not in r['input_ids'][1:]
        assert (task == 'PMC') == ('label' not in r) and (task != 'PMC' or (len(r['input_ids']) >= 2 and r['input_ids'][0] == EOS))   # PMC: <|endoftext|> + up to 127 targets
    assert len({r['id'] for r in rows}) == len(rows)
    return rows


def load(task, split):
    if task == 'PMC':
        return check(read_json(SOURCE / f'data/PMC/{split}.json'), task)
    return check(read_json(ROOT / f'data/{task}/{split}.json'), task)


def public():
    tok = tokenizer()
    for task in ('SST2', 'MNLI'):
        (ROOT / f'data/{task}').mkdir(exist_ok=False); label_ids(tok, task)
        for split in PUBLIC:
            src = read_json(SRC / f'{task}/{split}.json')
            if task == 'SST2':
                rows = [encode_sst2(tok, r['source_text'], r['label'], r['id']) for r in src]
            else:
                rows = [encode_mnli(tok, r['premise'], r['hypothesis'], r['semantic_label'], r['id']) for r in src]
            assert [r['label'] for r in rows] == [r['label'] for r in src]
            dump(ROOT / f'data/{task}/{split}.json', check(rows, task)); print(task, split, len(rows), 'truncated', sum(r['truncated'] for r in rows))


def private():
    import pyarrow.parquet as pq
    tok = tokenizer(); approved = read_json(ROOT / 'records/authorization_g14.json')['build_private']
    for task, n_train, n_dev, N in (('SST2', 67349, 872, 64005), ('MNLI', 392702, 9815, 388716)):
        if task not in approved:
            continue
        pub = [r for s in PUBLIC for r in read_json(SRC / f'{task}/{s}.json')]; pub_ids = {r['id'] for r in pub}
        raw = RAW / task.lower()
        train = pq.read_table(raw / 'train-00000-of-00001.parquet').to_pylist()
        dev_raw = pq.read_table(raw / ('validation-00000-of-00001.parquet' if task == 'SST2' else 'validation_matched-00000-of-00001.parquet')).to_pylist()
        assert len(train) == n_train and len(dev_raw) == n_dev
        excluded = Counter(); rows = []
        if task == 'SST2':
            pub_text = {norm(r['source_text']) for r in pub}
            for r in train:
                rid = f'SST2:train:{int(r["idx"])}'
                reason = 'public_record' if rid in pub_ids else 'public_text_duplicate' if norm(r['sentence']) in pub_text else None
                if reason:
                    excluded[reason] += 1; continue
                rows.append(encode_sst2(tok, r['sentence'], r['label'], rid))
            dev = [encode_sst2(tok, r['sentence'], r['label'], f'SST2:validation:{int(r["idx"])}') for r in dev_raw]
        else:
            pair = lambda p, h: norm(p) + '\n' + norm(h)
            pub_pair = {pair(r['premise'], r['hypothesis']) for r in pub}
            for r in train:
                rid = f'MNLI:train:{int(r["idx"])}'
                reason = ('public_record' if rid in pub_ids else 'empty_premise_or_hypothesis' if not norm(r['premise']) or not norm(r['hypothesis'])
                          else 'public_pair_duplicate' if pair(r['premise'], r['hypothesis']) in pub_pair else None)
                if reason:
                    excluded[reason] += 1; continue
                rows.append(encode_mnli(tok, r['premise'], r['hypothesis'], MNLI_LABELS[r['label']], rid))
            dev = [encode_mnli(tok, r['premise'], r['hypothesis'], MNLI_LABELS[r['label']], f'MNLI:validation_matched:{int(r["idx"])}') for r in dev_raw]
        assert len(rows) == N and not {r['id'] for r in rows} & pub_ids   # privacy contract: N of the accounting; public / private disjoint
        assert excluded['public_record'] == len(pub_ids) and len(rows) + sum(excluded.values()) == n_train
        dump(ROOT / f'data/{task}/private_full.json', check(rows, task)); dump(ROOT / f'data/{task}/glue_dev.json', check(dev, task))
        dump(ROOT / f'data/{task}/lock.json', dict(task=task, private_full=len(rows), excluded=dict(excluded), glue_dev=len(dev),
                                                   truncated_private=sum(r['truncated'] for r in rows), truncated_dev=sum(r['truncated'] for r in dev),
                                                   files={f: sha(ROOT / f'data/{task}/{f}.json') for f in ('private_full', 'glue_dev') + PUBLIC}))
        print(task, 'private_full', len(rows), 'glue_dev', len(dev), dict(excluded))


if __name__ == '__main__':
    dict(public=public, private=private)[sys.argv[1]]()
