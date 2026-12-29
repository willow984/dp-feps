"""Locked historical objectives; task-aware local data paths and final evaluations."""
from settings import ROOT,read_json,sha
import classification,phase16_mnli,scoring
from fields import raw_view,validate_record as validate_pm
from pubmed_v1.mlm import mlm_record_loss,record_logits as pm_logits
def relative_data(task,model,split):return f'data/{model}/{split}.json' if task=='PM' else f'data/{task}/{model}/{split}.json'
def loss_fn(task):
 if task=='PM':return lambda n,r:mlm_record_loss(n,raw_view(r))
 return {'SST2':classification,'MNLI':phase16_mnli}[task].record_loss
def logits(net,r,task):return pm_logits(net,raw_view(r))[0] if task=='PM' else {'SST2':classification,'MNLI':phase16_mnli}[task].record_logits(net,r)
def evaluate(net,rows,task,path):return {'PM':scoring,'SST2':classification,'MNLI':phase16_mnli}[task].evaluate(net,rows,document_output=path)
def validate(r,task):return {'PM':validate_pm,'SST2':classification.validate_record,'MNLI':phase16_mnli.validate_record}[task](r)
def data(task,model,split):
 if split not in ('public_basis','public_train','public_select','private_train','confirmation','confirmation_mismatched') or (split=='confirmation_mismatched' and task!='MNLI'):raise ValueError('Undeclared task split')
 rel=relative_data(task,model,split);manifest=read_json(ROOT/'records/input_context_phase16.json')
 if sha(ROOT/rel)!=manifest['files'][rel]:raise RuntimeError('Data changed '+rel)
 rows=read_json(ROOT/rel)
 for r in rows:validate(r,task)
 return rows
