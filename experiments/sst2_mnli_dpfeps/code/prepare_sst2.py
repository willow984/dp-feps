"""Deterministic balanced SST-2 splits, isolated by original-sentence ancestry.

No model scores are used. The fixed uploaded GLUE text/labels are authoritative;
Stanford's pinned trees are used only for exact phrase-to-parent attribution.
Unmapped, multiple-parent and validation-family phrases are excluded before
public selection. We keep at most one phrase per parent across training splits.
"""
from collections import defaultdict,Counter
from pathlib import Path
import hashlib,html,json,re,unicodedata
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from settings import ROOT,OLD,dump,read_json,sha
from classification import encode,WORDS

COUNTS={'public_basis':64,'public_train':1024,'public_select':256,'private_train':1024}
PTB={'-LRB-':'(','-RRB-':')','-LSB-':'[','-RSB-':']','-LCB-':'{','-RCB-':'}'}
def norm(text):return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())
def key(value):return hashlib.sha256(('round18_SST2_split_v1|'+value).encode()).hexdigest()
def tree_phrases(line):
    tokens=re.findall(r'\(|\)|[^()\s]+',line);position=0;phrases=[]
    def node():
        nonlocal position
        if tokens[position]!='(':raise ValueError('Malformed PTB node')
        position+=2 # Skip opening parenthesis and sentiment label; never use labels.
        leaves=[]
        while tokens[position]!=')':
            if tokens[position]=='(':leaves.extend(node())
            else:
                word=tokens[position];word=PTB.get(word,word)
                if word in ('``',"''"):word='"'
                leaves.append(word.replace('\\/','/'));position+=1
        position+=1;phrases.append(norm(' '.join(leaves)));return leaves
    full=norm(' '.join(node()))
    if position!=len(tokens):raise ValueError('PTB trailing tokens')
    return full,phrases

def run():
    output=ROOT/'data/SST2'
    if output.exists():raise RuntimeError('SST-2 splits already exist; no overwrite')
    ancestry=ROOT/'materials/classification/original_sentence_groups/stanford_original'
    provenance=read_json(ancestry/'provenance.json')
    for f in provenance['files']:
        if sha(ancestry/f['path'])!=f['sha256']:raise RuntimeError('Ancestry source changed')
    phrase_parents=defaultdict(set);heldout_parents=set();tree_counts={}
    for split in ('train','dev','test'):
        lines=(ancestry/(split+'.txt')).read_text().splitlines();tree_counts[split]=len(lines)
        for line in lines:
            full,phrases=tree_phrases(line);parent='stanford:'+key(full)
            if split!='train':heldout_parents.add(parent)
            for phrase in phrases:phrase_parents[phrase].add(parent)
    raw=ROOT/'materials/classification/raw/sst2'
    train=pq.read_table(raw/'train-00000-of-00001.parquet').to_pylist()
    validation=pq.read_table(raw/'validation-00000-of-00001.parquet').to_pylist()
    if len(train)!=67349 or len(validation)!=872:raise RuntimeError('Official row count differs')
    val_texts={norm(r['sentence']) for r in validation}
    val_groups=set().union(*(phrase_parents.get(norm(r['sentence']),set()) for r in validation))
    heldout_parents.update(val_groups)
    label_sets=defaultdict(set)
    for r in train:label_sets[norm(r['sentence'])].add(int(r['label']))
    excluded=Counter();by_parent=defaultdict(list);seen_text=set()
    for r in train:
        text=norm(r['sentence']);parents=phrase_parents.get(text,set())
        reason=None
        if text in val_texts:reason='validation_normalized_text'
        elif len(label_sets[text])!=1:reason='normalized_text_label_conflict'
        elif text in seen_text:reason='internal_normalized_duplicate'
        elif not parents:reason='unmapped_parent'
        elif len(parents)!=1:reason='ambiguous_multiple_parents'
        elif parents&heldout_parents:reason='validation_or_test_sentence_family'
        if reason:excluded[reason]+=1;continue
        seen_text.add(text);by_parent[next(iter(parents))].append(r)
    # One fragment per original sentence; independent hash chooses the fragment
    # before class balancing and before any evaluation.
    pool=[]
    for parent,rows in by_parent.items():
        chosen=min(rows,key=lambda r:(key('fragment:'+str(r['idx'])),int(r['idx'])))
        pool.append((parent,chosen))
    pool.sort(key=lambda item:(key('parent:'+item[0]),item[0]))
    tokenizers={name:AutoTokenizer.from_pretrained(str(OLD/'pretrained_model' if name=='roberta-base'
        else ROOT/'materials/models'/name),local_files_only=True,use_fast=True) for name in ('roberta-base','roberta-large')}
    verbalizers={n:[t.encode(w,add_special_tokens=False) for w in WORDS] for n,t in tokenizers.items()}
    if any(any(len(ids)!=1 for ids in values) for values in verbalizers.values()):raise RuntimeError('Label tokenization')
    validation_records={n:[encode(t,r['sentence'],r['label'],'SST2:validation:'+str(r['idx']),'validation',
        sorted(phrase_parents.get(norm(r['sentence']),set()))) for r in validation] for n,t in tokenizers.items()}
    used_prefixes={n:{tuple(r['input_ids']) for r in records} for n,records in validation_records.items()}
    chosen={s:[] for s in COUNTS};encoded={n:{s:[] for s in COUNTS} for n in tokenizers}
    cursor=0
    for split,count in COUNTS.items():
        labels=Counter()
        while len(chosen[split])<count:
            if cursor>=len(pool):raise RuntimeError('Not enough isolated original-sentence families; stop')
            parent,r=pool[cursor];cursor+=1;label=int(r['label'])
            if labels[label]>=count//2:excluded['class_quota_skip']+=1;continue
            records={n:encode(t,r['sentence'],label,'SST2:train:'+str(r['idx']),'train',[parent]) for n,t in tokenizers.items()}
            if any(tuple(rec['input_ids']) in used_prefixes[n] for n,rec in records.items()):
                excluded['tokenized_input_collision']+=1;continue
            labels[label]+=1;chosen[split].append(dict(idx=int(r['idx']),label=label,parent=parent,text_sha256=key(norm(r['sentence']))))
            for n,rec in records.items():encoded[n][split].append(rec);used_prefixes[n].add(tuple(rec['input_ids']))
    for name in tokenizers:
        for split,records in encoded[name].items():dump(output/name/(split+'.json'),records)
        dump(output/name/'confirmation.json',validation_records[name])
    audit=dict(status='passed',task='SST2',algorithm='sha256_parent_order_one_hash_selected_fragment_per_parent_then_fixed_balanced_quotas_v1',
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in raw.glob('*.parquet')},
        ancestry_provenance=provenance,ancestry_tree_counts=tree_counts,
        candidate_original_sentence_groups=len(pool),excluded_counts=dict(excluded),
        counts=COUNTS,confirmation_count=872,class_balance={s:dict(Counter(r['label'] for r in rows)) for s,rows in chosen.items()},
        selected_rows=chosen,verbalizers=verbalizers,
        cross_split_original_id_collisions=0,cross_split_normalized_text_collisions=0,cross_split_parent_collisions=0,
        cross_split_tokenized_input_collisions=0,official_validation_used_for='final_evaluation_only_in_later_stage',
        near_duplicate_limitation='Exact normalized phrases with one attributable original Stanford PTB parent only; unmapped/ambiguous phrases excluded. Semantic near duplicates or related reviews across different original sentences are not proven absent.',
        truncation_policy='Reserve prompt + mask + special tokens, truncate sentence only; 128 total. Uploaded source text and label are kept.',
        data_files={p.relative_to(ROOT).as_posix():sha(p) for p in output.rglob('*.json')})
    dump(output/'manifest.json',audit);dump(ROOT/'checks/data_audit_SST2.json',audit)
    print('SST2_SPLITS_COMPLETE '+json.dumps(dict(groups=len(pool),excluded=dict(excluded),verbalizers=verbalizers)),flush=True)
if __name__=='__main__':run()
