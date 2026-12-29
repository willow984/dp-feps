"""Evaluation with exact training RNG preservation and original FP32 CE."""
import json,math,torch
from settings import ROOT,read_json,sha
from phase16_tasks import data,logits,validate
from phase24_engine import tensor_sha

def records(task,split):
 import os
 if (split=='explore_audit' and os.environ.get('GOAL_S2_AUDIT')!='1') or split.startswith(('private_train','confirmation')):raise PermissionError('Forbidden evaluation split')
 if split=='public_select':return data(task,'roberta-base',split),ROOT/(f'data/roberta-base/{split}.json' if task=='PM' else f'data/{task}/roberta-base/{split}.json')
 assert task not in ('PM','WT') and split in ('explore_dev','explore_audit');lock=read_json(ROOT/f'data/phase20/{task}/lock.json');item=lock['split_files'][split];p=ROOT/item['path'];assert sha(p)==item['sha256']
 rows=read_json(p)
 for r in rows:validate(r,task)
 return rows,p

def state_hashes(streams):
 out={'torch_cpu':tensor_sha(torch.get_rng_state()),'torch_cuda':tensor_sha(torch.cuda.get_rng_state())}
 for name in ('sample','core','tail'):
  try:out[name]=tensor_sha(getattr(streams,name).get_state())
  except (RuntimeError,NotImplementedError) as e:out[name]='state_unavailable:'+str(e)
 return out

@torch.no_grad()
def evaluate(net,rows,task,path,streams):
 before=state_hashes(streams)
 if task in ('PM','WT'):
  import scoring
  groups=scoring.evaluate(net,rows,document_output=path)  # eval mode inside, restores training mode
  after=state_hashes(streams);assert before==after,'Evaluation advanced training RNG'
  a=groups['all'];return dict(loss=a['token_weighted_loss'],accuracy=a['token_accuracy'],records=len(rows),masked_tokens=a['masked_tokens'],groups=groups,random_streams_before=before,random_streams_after=after)
 training=net.training;net.eval();losses=[];correct=0
 try:
  with path.open('x') as f:
   for r in rows:
    z=logits(net,r,task);loss=float(torch.nn.functional.cross_entropy(z[None],torch.tensor([r['label']],device=z.device)));prob=z.softmax(-1).double().cpu().tolist();pred=int(z.argmax())
    assert math.isfinite(loss) and all(math.isfinite(x) for x in prob)
    f.write(json.dumps(dict(id=r['id'],label=r['label'],label_logits=z.double().cpu().tolist(),probabilities=prob,prediction=pred,loss=loss))+'\n');losses.append(loss);correct+=pred==r['label']
 finally:net.train(training)
 after=state_hashes(streams);assert before==after,'Evaluation advanced training RNG'
 return dict(loss=sum(losses)/len(losses),accuracy=correct/len(losses),records=len(rows),random_streams_before=before,random_streams_after=after)
