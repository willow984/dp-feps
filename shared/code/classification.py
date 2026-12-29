"""Fixed SST-2 prompt and conditional two-verbalizer cross entropy."""
import json
import torch
from torch.nn import functional as F

TEMPLATE='*cls**sent_0*_It_was*mask*.*sep+*'
WORDS=(' terrible',' great')

def validate_record(r):
    if r.get('task')!='SST2' or r['label'] not in (0,1): raise ValueError('SST-2 label/task')
    ids,mask=r['input_ids'],r['attention_mask']
    p=r['mask_position'];v=r['verbalizer_ids']
    if len(ids)!=128 or len(mask)!=128 or len(v)!=2 or v[0]==v[1]: raise ValueError('SST-2 length/verbalizer contract')
    if not isinstance(p,int) or not 0<=p<128 or ids[p]!=r['mask_token_id'] or not mask[p]: raise ValueError('Missing label mask')
    if ids.count(r['mask_token_id'])!=1 or any(x not in (0,1) for x in mask): raise ValueError('Exactly one label mask required')
    return r

def encode(tokenizer,text,label,source_id,split,group_ids=None):
    words=[tokenizer.encode(w,add_special_tokens=False) for w in WORDS]
    if any(len(x)!=1 for x in words): raise RuntimeError('Verbalizer is not a single token')
    # Match the uploaded template token-by-token, reserving its label mask.
    suffix=tokenizer.encode(' It was',add_special_tokens=False)+[tokenizer.mask_token_id]+tokenizer.encode('.',add_special_tokens=False)
    sentence=tokenizer.encode(text,add_special_tokens=False)
    limit=128-len(suffix)-2
    ids=[tokenizer.cls_token_id]+sentence[:limit]+suffix+[tokenizer.sep_token_id]
    p=1+min(len(sentence),limit)+len(suffix)-2
    # Derive rather than assume punctuation token count.
    p=ids.index(tokenizer.mask_token_id)
    mask=[1]*len(ids);pad=128-len(ids)
    result=dict(task='SST2',id=source_id,source=dict(task='SST2',split=split,idx=int(source_id.split(':')[-1])),
        source_text=text,label=int(label),group_ids=group_ids or [],template=TEMPLATE,
        input_ids=ids+[tokenizer.pad_token_id]*pad,attention_mask=mask+[0]*pad,
        mask_position=p,mask_token_id=tokenizer.mask_token_id,verbalizer_ids=[x[0] for x in words],
        sentence_tokens_before_truncation=len(sentence),sentence_tokens_kept=min(len(sentence),limit))
    return validate_record(result)

def record_logits(net,r):
    validate_record(r);device=next(net.parameters()).device
    ids=torch.tensor([r['input_ids']],device=device);mask=torch.tensor([r['attention_mask']],device=device)
    logits=net(input_ids=ids,attention_mask=mask).logits[0,r['mask_position']]
    return logits[r['verbalizer_ids']]

def record_loss(net,r):
    logits=record_logits(net,r)
    return F.cross_entropy(logits[None,:],torch.tensor([r['label']],device=logits.device))

@torch.no_grad()
def evaluate(net,records,document_output=None):
    was_training=net.training;net.eval();losses=[];correct=0
    handle=None if document_output is None else document_output.open('x')
    try:
        for r in records:
            logits=record_logits(net,r);loss=float(F.cross_entropy(logits[None,:],torch.tensor([r['label']],device=logits.device)))
            probability=logits.softmax(-1).double().cpu().tolist();prediction=int(logits.argmax())
            losses.append(loss);correct+=int(prediction==r['label'])
            if handle: handle.write(json.dumps(dict(id=r['id'],source=r['source'],label=r['label'],prediction=prediction,
                probabilities=probability,loss=loss,verbalizer_ids=r['verbalizer_ids']))+'\n')
    finally:
        if handle:handle.close()
        net.train(was_training)
    return dict(all=dict(loss=sum(losses)/len(losses),accuracy=correct/len(losses),documents=len(losses)),
        objective='cross_entropy_conditioned_on_two_label_tokens',words=list(WORDS))
