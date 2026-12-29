"""Fixed endpoint metrics: all 19 targets, protected 4, remaining 15."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from fields import PROTECTED_TARGET_INDICES,raw_view
from pubmed_v1.mlm import record_logits

@torch.no_grad()
def evaluate(net, records, document_output=None):
    was_training=net.training; net.eval()
    slots={'all':list(range(19)), 'field':list(PROTECTED_TARGET_INDICES),
           'ordinary':[j for j in range(19) if j not in PROTECTED_TARGET_INDICES]}
    totals={name:dict(loss=0.,correct=0,tokens=0,documents=0) for name in slots}
    stream=None
    try:
        if document_output is not None:
            stream=Path(document_output).open('x')
        for record in records:
            logits,targets=record_logits(net,raw_view(record))
            loss=F.cross_entropy(logits,targets,reduction='none').double()
            if not torch.isfinite(loss).all(): raise RuntimeError('Nonfinite endpoint')
            predictions=logits.argmax(-1)
            correct=predictions==targets
            document_groups={}
            for name,indices in slots.items():
                t=totals[name];t['loss']+=float(loss[indices].sum())
                t['correct']+=int(correct[indices].sum());t['tokens']+=len(indices);t['documents']+=1
                if stream is not None:
                    document_groups[name]=dict(loss_sum=float(loss[indices].sum()),
                        document_mean_loss=float(loss[indices].sum())/len(indices),
                        correct_tokens=int(correct[indices].sum()),masked_tokens=len(indices))
            if stream is not None:
                if 'id' not in record:raise RuntimeError('Evaluation record ID is missing')
                stream.write(json.dumps(dict(id=record['id'],source_split=record.get('source_split'),
                    targets=targets.tolist(),predictions=predictions.tolist(),token_losses=loss.tolist(),
                    metrics=document_groups),ensure_ascii=False)+'\n')
    finally:
        if stream is not None:stream.close()
        net.train(was_training)
    result={}
    for name,t in totals.items():
        if not t['tokens']: raise RuntimeError('Empty evaluation set')
        result[name]=dict(document_mean_loss=t['loss']/t['tokens'],token_weighted_loss=t['loss']/t['tokens'],
                          token_accuracy=t['correct']/t['tokens'],documents=t['documents'],
                          masked_tokens=t['tokens'],correct_tokens=t['correct'])
    return result
