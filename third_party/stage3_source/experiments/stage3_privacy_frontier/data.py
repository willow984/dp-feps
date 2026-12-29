"""Lock unused SST phrases, excluding known sentence-tree relatives."""
import csv
import hashlib
import json
import random
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2]
PROJECT = SOURCE.parent
DATA = PROJECT/'DP_GRAPE/roberta_finetuning/data'
ROOT = PROJECT/'experiment_results/stage3_exp7_privacy_frontier_20260920/training'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''): h.update(chunk)
    return h.hexdigest()


def norm(s):
    return ' '.join(s.lower().replace('-lrb-', '(').replace('-rrb-', ')').split())


def read(p):
    with Path(p).open() as f: return list(csv.DictReader(f, delimiter='\t'))


def write(p, rows):
    with p.open('x', newline='') as f:
        w=csv.DictWriter(f, fieldnames=['sentence','label'], delimiter='\t')
        w.writeheader(); w.writerows(rows)


def prepare():
    target=ROOT/'splits'; manifest=target/'split_manifest.json'
    if manifest.exists():
        doc=json.loads(manifest.read_text())
        for path, digest in doc['files'].items():
            if sha(path)!=digest: raise RuntimeError('Locked split/source changed')
        return doc
    history=sorted((DATA/'k-shot-1k-test/SST-2').glob('*/*.tsv'))
    used={norm(r['sentence']) for p in history for r in read(p) if 'sentence' in r}
    orig=DATA/'original/SST-2/original'
    tokens=(orig/'SOStr.txt').read_text().splitlines()
    trees=(orig/'STree.txt').read_text().splitlines()
    if len(tokens)!=len(trees): raise RuntimeError('SST tree/source length mismatch')
    owners=defaultdict(set); bad_roots=set()
    for root_id,(sent,tree) in enumerate(zip(tokens,trees)):
        words=sent.split('|'); parents=list(map(int, tree.split('|')))
        children=defaultdict(list)
        for i,parent in enumerate(parents): children[parent-1].append(i)
        @lru_cache(None)
        def phrase(i):
            return words[i] if i<len(words) else ' '.join(phrase(c) for c in children[i])
        phrases={norm(phrase(i)) for i in range(len(parents))}
        for s in phrases: owners[s].add(root_id)
        if phrases & used: bad_roots.add(root_id)
    source=DATA/'original/SST-2/train.tsv'
    candidates={}; conflicts=set()
    for r in read(source):
        s=norm(r['sentence'])
        if s in candidates and candidates[s]['label'] != r['label']: conflicts.add(s)
        candidates[s]=r
    candidates={s:r for s,r in candidates.items() if s not in used|conflicts
                and owners[s] and not owners[s]&bad_roots}
    rng=random.Random(20260920); blocked=set(); selected={}
    # Reserve sentence-tree groups jointly across confirmation and nonmembers.
    for name, count in [('confirmation',1024),('nonmembers',512)]:
        subset=[]
        for label in ('0','1'):
            pool=sorted(s for s,r in candidates.items() if r['label']==label)
            rng.shuffle(pool); chosen=0
            for s in pool:
                if owners[s] & blocked: continue
                subset.append(candidates[s]); chosen+=1
                if chosen==count: break
            if chosen!=count:
                raise RuntimeError(f'Insufficient untouched SST sentence groups for {name}; need external labeled data')
        rng.shuffle(subset); selected[name]=subset
        for row in subset: blocked.update(owners[norm(row['sentence'])])
    members=read(DATA/'k-shot-1k-test/SST-2/512-42/train.tsv')
    if len(members)!=1024 or len({norm(r['sentence']) for r in members})!=1024:
        raise RuntimeError('Member records contain normalized duplicates; review attack split before proceeding')
    attack_rng=random.Random(20260921)
    for prefix, rows in [('members',members),('nonmembers',selected.pop('nonmembers'))]:
        dev=[]; test=[]
        for label in ('0','1'):
            part=[r for r in rows if r['label']==label]; attack_rng.shuffle(part)
            if len(part)!=512: raise RuntimeError('Unbalanced attack classes')
            dev.extend(part[:256]);test.extend(part[256:])
        selected[prefix+'_threshold']=dev;selected[prefix+'_test']=test
    target.mkdir(parents=True,exist_ok=True)
    for name, rows in selected.items(): write(target/(name+'.tsv'),rows)
    paths=[*history, source, orig/'SOStr.txt', orig/'STree.txt', *target.glob('*.tsv')]
    doc=dict(status='locked', split_seed=20260920, attack_seed=20260921,
             confirmation_size=2048, source='Local original GLUE SST-2 train.tsv with Stanford sentence trees',
             known_history_files=len(history), known_history_unique_texts=len(used),
             sentence_trees=len(tokens), excluded_sentence_trees=len(bad_roots),
             eligible_texts=len(candidates), normalized_overlap=0,
             sentence_tree_overlap_with_history_or_between_confirmation_and_nonmember_pool=0,
             limits='Local stored k-shot splits conservatively excluded; cannot certify undocumented external use, upstream pretraining, or paraphrases outside SST trees. Multiple phrases within a set and across attack threshold/test subdivisions may share a sentence tree; record-level attack intervals assume independence and are descriptive. Members intentionally come from historical training.',
             files={str(p):sha(p) for p in paths})
    manifest.write_text(json.dumps(doc,indent=2)+'\n')
    return doc


if __name__=='__main__':
    print(json.dumps(prepare(),indent=2))
