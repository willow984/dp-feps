"""Phase 18 objectives and evaluation. One record = one privacy unit.

E2E: loss on target tokens (reference + <|endoftext|>) given "MR ||".
PMC: next-token loss on up to 127 tokens after a leading <|endoftext|>.
Per-record loss = mean token cross-entropy, before per-record clipping.
"""
import json, sys
from pathlib import Path
import torch
from torch.nn import functional as F

from settings import ROOT, read_json, sha

EOS = 50256
_LOCK = None


def lock():
    global _LOCK
    if _LOCK is None:
        _LOCK = read_json(ROOT / 'records/input_lock_phase18.json')
    return _LOCK


def relative_data(task, split):
    return f'data/{task}/{split}.json'


def data(task, split):
    rel = relative_data(task, split)
    if sha(ROOT / rel) != lock()['files'][rel]:
        raise RuntimeError('Data changed ' + rel)
    rows = read_json(ROOT / rel)
    for r in rows:
        if r['task'] != task or not r['input_ids'] or (task == 'E2E' and not 0 < r['target_start'] < len(r['input_ids'])):
            raise RuntimeError('Invalid record ' + r['id'])
    return rows


def positions(record):
    ids = record['input_ids']
    start = record['target_start'] if record['task'] == 'E2E' else 1
    return ids, start


def record_logits(net, record):
    """Logits at the positions that predict the target tokens, and those targets."""
    ids, start = positions(record)
    device = next(net.parameters()).device
    x = torch.tensor([ids], device=device)
    hidden = net.transformer(input_ids=x, use_cache=False)[0][0]
    logits = net.lm_head(hidden[start - 1:len(ids) - 1])
    targets = x[0, start:]
    if logits.shape[0] != targets.numel() or not targets.numel():
        raise RuntimeError('Target alignment')
    return logits, targets


def loss_fn(task):
    def loss(net, record):
        logits, targets = record_logits(net, record)
        return F.cross_entropy(logits, targets, reduction='mean')
    return loss


def logits(net, record, task=None):
    return record_logits(net, record)[0]


@torch.no_grad()
def evaluate(net, rows, task, path=None):
    was = net.training; net.eval()
    doc_loss = tok_loss = 0.; tokens = correct = 0
    handle = None if path is None else Path(path).open('x')
    try:
        for r in rows:
            lg, t = record_logits(net, r)
            losses = F.cross_entropy(lg, t, reduction='none').double()
            if not torch.isfinite(losses).all():
                raise RuntimeError('Nonfinite evaluation loss')
            hit = (lg.argmax(-1) == t)
            doc_loss += float(losses.mean()); tok_loss += float(losses.sum())
            tokens += t.numel(); correct += int(hit.sum())
            if handle:
                handle.write(json.dumps(dict(id=r['id'], loss=float(losses.mean()), tokens=t.numel(),
                                             correct=int(hit.sum()))) + '\n')
    finally:
        if handle:
            handle.close()
        net.train(was)
    return dict(all=dict(document_mean_loss=doc_loss / len(rows), token_weighted_loss=tok_loss / tokens,
                         token_accuracy=correct / tokens, documents=len(rows), target_tokens=tokens,
                         correct_tokens=correct))


GENERATION = dict(num_beams=5, max_new_tokens=64, length_penalty=1.0, early_stopping=True, do_sample=False,
                  no_repeat_ngram_size=0, num_return_sequences=1)


@torch.no_grad()
def generate_e2e(net, path):
    """Fixed beam search on all 630 test MRs (batch 1); returns BLEU and ROUGE-L."""
    sys.path.append(str(ROOT / 'vendor/metrics_lib'))
    import sacrebleu
    from rouge_score import rouge_scorer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'materials/models/gpt2'), local_files_only=True)
    mrs = data_mrs()
    was = net.training; net.eval(); net.config.use_cache = True
    device = next(net.parameters()).device; outputs = []
    try:
        with Path(path).open('x') as handle:
            for m in mrs:
                x = torch.tensor([m['prompt_ids']], device=device)
                y = net.generate(x, attention_mask=torch.ones_like(x), eos_token_id=EOS, pad_token_id=EOS, **GENERATION)
                new = y[0, x.shape[1]:].tolist()
                if EOS in new:
                    new = new[:new.index(EOS)]
                text = tok.decode(new, skip_special_tokens=True).strip()
                outputs.append(text)
                handle.write(json.dumps(dict(id=m['id'], mr=m['mr'], generation=text, refs=m['refs'])) + '\n')
    finally:
        net.config.use_cache = False; net.train(was)
    width = max(len(m['refs']) for m in mrs)
    streams = [[m['refs'][k] if k < len(m['refs']) else None for m in mrs] for k in range(width)]
    bleu = sacrebleu.corpus_bleu(outputs, streams)
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
    rouge = sum(max(scorer.score(ref, out)['rougeL'].fmeasure for ref in m['refs']) for m, out in zip(mrs, outputs)) / len(mrs)
    return dict(bleu=bleu.score, bleu_signature=str(bleu), rougeL_f=rouge, mrs=len(mrs), generation=GENERATION,
                empty_generations=sum(not o for o in outputs))


def data_mrs():
    rel = 'data/E2E/test_mrs.json'
    if sha(ROOT / rel) != lock()['files'][rel]:
        raise RuntimeError('Test MR file changed')
    return read_json(ROOT / rel)
