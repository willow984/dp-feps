import torch,statistics as st
from settings import ROOT,read_json,setup_torch,model,dump
from phase20_safety import install
from phase16_tasks import data,loss_fn
from goal_engine import build,LN_NAMES
install('measure_share');setup_torch();out={}
for task in ('SST2','MNLI'):
 row=dict(read_json(ROOT/f'configs/c1/G1_core_{task}_none_S1000_R13.json'),core_extra='lnghead')
 net=model(13,model_name='roberta-base');eng=build(net,row,loss_fn(task));train=data(task,'roberta-base','public_basis')
 ln=torch.zeros(eng.total_coordinates,dtype=torch.bool,device=eng.device);hd=ln.clone();bias=ln.clone();proj=ln.clone()
 for b in eng.carrier.blocks:
  sl=slice(b['start'],b['end'])
  if b['name'] in LN_NAMES:ln[sl]=True
  elif b['name']=='lm_head.dense.weight':hd[sl]=True
  elif b['projected']:proj[sl]=True
  else:bias[sl]=True
 rows=[]
 for i,r in enumerate(train[:48]):
  torch.manual_seed(i);g=eng.carrier.raw_gradient(r).double();t=float(g.square().sum())
  rows.append(dict(total=t**.5,ln=float(g[ln].square().sum())/t,head=float(g[hd].square().sum())/t,bias=float(g[bias].square().sum())/t,rank1=float(g[proj].square().sum())/t))
 out[task]={k:st.median([x[k] for x in rows]) for k in rows[0]};out[task]['C']=row['C'];out[task]['frac_clipped']=sum(x['total']>row['C'] for x in rows)/len(rows)
 print(task,out[task],flush=True);del eng,net;torch.cuda.empty_cache()
dump(ROOT/'checks/gradient_share_c1.json',out)
