"""Locked MNLI three-verbalizer objective, semantic HF labels and reserved mask."""
import unicodedata
import torch
import classification
TEMPLATE='*cls**sent-_0*?*mask*,*+sentl_1**sep+*'
LABELS=('entailment','neutral','contradiction')
WORDS=(' Yes',' Maybe',' No')
def norm(text):return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())
def validate_record(r):
 if r.get('task')!='MNLI' or r.get('label') not in (0,1,2) or r.get('semantic_label')!=LABELS[r['label']]:raise ValueError('MNLI semantic label/task')
 ids,mask=r['input_ids'],r['attention_mask'];p=r['mask_position'];v=r['verbalizer_ids']
 if len(ids)!=128 or len(mask)!=128 or len(v)!=3 or len(set(v))!=3:raise ValueError('MNLI length/verbalizer')
 if not isinstance(p,int) or not 0<=p<128 or ids[p]!=r['mask_token_id'] or not mask[p] or ids.count(r['mask_token_id'])!=1 or any(x not in (0,1) for x in mask):raise ValueError('Exactly one protected MNLI label mask required')
 if not norm(r['premise']) or not norm(r['hypothesis']):raise ValueError('Empty MNLI sentence')
 return r
def encode(tokenizer,premise,hypothesis,semantic_label,source_id,split):
 if semantic_label not in LABELS:raise ValueError('Label must first be converted to semantics')
 words=[tokenizer.encode(w,add_special_tokens=False) for w in WORDS]
 if any(len(x)!=1 for x in words):raise RuntimeError('MNLI verbalizer must be one token')
 # Uploaded parser actually deletes one character, not one token.
 a=tokenizer.encode(premise[:-1],add_special_tokens=False)
 b=tokenizer.encode(' '+hypothesis[:1].lower()+hypothesis[1:],add_special_tokens=False)
 question=[tokenizer.convert_tokens_to_ids('?')];comma=[tokenizer.convert_tokens_to_ids(',')]
 fixed=3+len(question)+len(comma);budget=128-fixed;ka,kb=len(a),len(b)
 # Deterministic longest-first pair truncation; mask/template/specials reserved.
 while ka+kb>budget:
  if ka>=kb:ka-=1
  else:kb-=1
 ids=[tokenizer.cls_token_id]+a[:ka]+question+[tokenizer.mask_token_id]+comma+b[:kb]+[tokenizer.sep_token_id]
 p=1+ka+len(question);pad=128-len(ids)
 r=dict(task='MNLI',id=source_id,source=dict(task='MNLI',split=split,idx=int(source_id.split(':')[-1])),premise=premise,hypothesis=hypothesis,
  source_text=premise+'\n'+hypothesis,semantic_label=semantic_label,label=LABELS.index(semantic_label),group_ids=[norm(premise),norm(hypothesis)],template=TEMPLATE,
  input_ids=ids+[tokenizer.pad_token_id]*pad,attention_mask=[1]*len(ids)+[0]*pad,mask_position=p,mask_token_id=tokenizer.mask_token_id,
  verbalizer_ids=[x[0] for x in words],sentence_tokens_before_truncation=[len(a),len(b)],sentence_tokens_kept=[ka,kb],truncation_rule='longest_first_tie_premise_reserve_template')
 return validate_record(r)
def record_logits(net,r):
 validate_record(r);device=next(net.parameters()).device
 value=net(input_ids=torch.tensor([r['input_ids']],device=device),attention_mask=torch.tensor([r['attention_mask']],device=device)).logits[0,r['mask_position']]
 return value[r['verbalizer_ids']]
def record_loss(net,r):
 v=record_logits(net,r);return torch.nn.functional.cross_entropy(v[None,:],torch.tensor([r['label']],device=v.device))
@torch.no_grad()
def evaluate(net,records,document_output=None):
 # Same FP32 CE/probability convention as the existing SST2 objective.
 import json,math
 was_training=net.training;net.eval();losses=[];correct=0
 handle=None if document_output is None else document_output.open('x')
 try:
  for r in records:
   v=record_logits(net,r);loss=float(torch.nn.functional.cross_entropy(v[None,:],torch.tensor([r['label']],device=v.device)))
   probs=v.softmax(-1).double().cpu().tolist();pred=int(v.argmax())
   if not math.isfinite(loss) or any(not math.isfinite(x) for x in probs):raise RuntimeError('Nonfinite MNLI predictions')
   losses.append(loss);correct+=int(pred==r['label'])
   if handle:handle.write(json.dumps(dict(id=r['id'],source=r['source'],label=r['label'],semantic_label=r['semantic_label'],prediction=pred,probabilities=probs,loss=loss,verbalizer_ids=r['verbalizer_ids']))+'\n')
 finally:
  if handle:handle.close()
  net.train(was_training)
 if not losses:raise ValueError('Empty evaluation set')
 return dict(all=dict(loss=sum(losses)/len(losses),accuracy=correct/len(losses),documents=len(losses)),objective='cross_entropy_conditioned_on_three_label_tokens',words=list(WORDS),labels=list(LABELS))
