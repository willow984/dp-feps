"""Isolated round-18 inputs; phase one supports RoBERTa-large only."""
from pathlib import Path
import hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'vendor';SOURCE=OLD/'stage3_source';MODEL=ROOT/'materials/models/roberta-large'
PYTHON=Path((ROOT/'runtime/python.txt').read_text().strip())
sys.path.insert(0,str(OLD/'runtime_lib'))
for p in [OLD,OLD/'geometry',SOURCE,SOURCE/'dpgrape_pkg',SOURCE/'roberta_finetuning']:
 if str(p) not in sys.path:sys.path.append(str(p))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',DP_GRAPE_STAGE7_SOURCE=str(SOURCE))
os.environ.setdefault('OMP_NUM_THREADS','2')
def read_json(path):return json.loads(Path(path).read_text())
def dump(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def protocol():return read_json(ROOT/'configs/protocol.json')
def data(split,model_name='roberta-large',task='PM'):
 if split not in {'public_basis','public_train','public_select','private_train','confirmation'}:raise ValueError('Undeclared split')
 if model_name not in {'roberta-base','roberta-large','bert-base-uncased'}:raise ValueError('Undeclared tokenizer')
 target=ROOT/'data'/model_name/(split+'.json') if task=='PM' else ROOT/'data'/task/model_name/(split+'.json')
 if sha(target)!=protocol()['data_files'][target.relative_to(ROOT).as_posix()]:raise RuntimeError('Data changed: '+str(target))
 rows=read_json(target)
 if task=='SST2':
  from classification import validate_record
  for r in rows:validate_record(r)
 elif task=='PM' and model_name.startswith('roberta'):
  from fields import validate_record
  for r in rows:validate_record(r)
 return rows
def setup_torch():
 import torch
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
def model(seed,device='cuda:0',model_name='roberta-large'):
 import torch
 if model_name=='legacy':
  from experiments.stage3_privacy_frontier import runner
  if not Path(runner.__file__).resolve().is_relative_to(SOURCE):raise RuntimeError('Import escaped independent copy')
  runner.MODEL=OLD/'pretrained_model';result=runner.build_model(int(seed),device)
 else:
  from transformers import RobertaForMaskedLM
  if model_name not in {'roberta-base','roberta-large'}:raise ValueError('BERT training outside phase one')
  location=MODEL if model_name=='roberta-large' else OLD/'pretrained_model'
  torch.manual_seed(int(seed))
  result,info=RobertaForMaskedLM.from_pretrained(str(location),local_files_only=True,torch_dtype=torch.float32,output_loading_info=True,attn_implementation='eager')
  if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError('Pretrained MLM state mismatch: '+str(info))
  result=result.to(device)
 if result.roberta.embeddings.word_embeddings.weight is not result.lm_head.decoder.weight or result.lm_head.bias is not result.lm_head.decoder.bias:raise RuntimeError('Canonical shared vocabulary/bias aliases broken')
 return result
def verify_static(stage='public'):
 if stage not in ('public','formal'):raise ValueError('Undeclared stage')
 from phase5_lock import verify
 return verify()
def job(stage,run_id):
 if stage not in ('public','formal'):raise ValueError('Undeclared stage')
 from phase5_contract import get_job
 return get_job(stage,run_id)
