"""G0-3: public H32 geometry (Q8, R4) and H32/Ew tail scales for an MLM task, same rule as PubMed
(prepare_phase1_geometry): mean canonical shared-vocabulary gradient over 64 public_basis records (eval mode,
seed-13 model), SVD -> left8/right4, scale = 0.05/q90 (linear) of projected (H32) / full (Ew) gradient norms.
Usage: g0_geometry.py <basis_json> <out_dir|--compare DIR> [model_name]
--compare recomputes into memory and compares with an existing geometry (script validation on PubMed)."""
import sys,time,json
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from settings import ROOT,dump,sha,setup_torch,model,read_json
from fields import raw_view,validate_record
from pubmed_v1.mlm import mlm_record_loss
def orient(x):
 positions=x.abs().argmax(dim=0);return x*x[positions,torch.arange(x.shape[1])].sign()
def compute(records,model_name):
 net=model(13,model_name=model_name);net.eval()
 for p in net.parameters():p.requires_grad_(False)
 weight=net.roberta.embeddings.word_embeddings.weight;weight.requires_grad_(True);versions={n:p._version for n,p in net.named_parameters()}
 acc=torch.zeros(tuple(weight.shape),dtype=torch.float64);full=[]
 for r in records:
  loss=mlm_record_loss(net,raw_view(r));g,=torch.autograd.grad(loss,(weight,));assert torch.isfinite(g).all()
  v=g.detach().double().cpu();acc.add_(v);full.append(float(v.norm()))
 acc.div_(len(records));eig,vec=torch.linalg.eigh(acc.T@acc);idx=torch.argsort(eig,descending=True)[:8];e8=eig[idx];assert float(e8[-1])>0
 right8=orient(vec[:,idx]);q=(acc@right8/e8.sqrt()[None,:]).float().contiguous();r=right8[:,:4].float().contiguous()
 for v in (q,r):assert float((v.double().T@v.double()-torch.eye(v.shape[1],dtype=torch.float64)).abs().max())<1e-5
 proj=[]
 for rec in records:
  loss=mlm_record_loss(net,raw_view(rec));g,=torch.autograd.grad(loss,(weight,));proj.append(float((q.double().T@(g.detach().double().cpu()@r.double())).norm()))
 assert all(p._version==versions[n] for n,p in net.named_parameters())
 scales={}
 for m,vals in (('H32',proj),('Ew',full)):
  q90=float(torch.quantile(torch.tensor(vals,dtype=torch.float64),.9,interpolation='linear'));scales[m]=dict(q90_tail_norm=q90,scale=.05/q90,records=len(records))
 sv=e8.sqrt().tolist();return q,r,scales,dict(top8_singular_values=sv,energy_top8_over_frobenius2=float(e8.sum()/acc.square().sum()))
def main():
 setup_torch();torch.cuda.set_device(0);basis=Path(sys.argv[1]).resolve();target=sys.argv[2];model_name=sys.argv[3] if len(sys.argv)>3 else 'roberta-base'
 records=read_json(basis);assert len(records)==64
 for x in records:validate_record(x)
 t0=time.monotonic();q,r,scales,diag=compute(records,model_name)
 if target=='--compare':
  ref=Path(sys.argv[4]).resolve();q0=torch.load(ref/'public_left_q8.pt',weights_only=True);r0=torch.load(ref/'public_right_r4.pt',weights_only=True);meta=read_json(ref/'metadata.json')
  res=dict(q_max_abs_diff=float((q-q0).abs().max()),r_max_abs_diff=float((r-r0).abs().max()),
   h32_scale=(scales['H32']['scale'],meta['tail_scales']['H32']['scale']),ew_scale=(scales['Ew']['scale'],meta['tail_scales']['Ew']['scale']),basis_sha256=sha(basis),ref_basis_sha256=meta.get('public_basis_sha256'))
  print(json.dumps(res,indent=1));return
 out=ROOT/target;out.mkdir(parents=True,exist_ok=False)
 torch.save(q,out/'public_left_q8.pt');torch.save(r,out/'public_right_r4.pt')
 dump(out/'metadata.json',dict(status='complete',item='G0-3',model_name=model_name,public_only=True,accessed_split='public_basis',completed_records=len(records),
  source_model_sha256=sha((ROOT/'vendor/pretrained_model/model.safetensors') if model_name=='roberta-base' else (ROOT/'materials/models/roberta-large/model.safetensors')),
  rule='SVD of unweighted mean canonical shared-vocabulary gradient; left8/right4',clipping_scale_rule='0.05/q90(norm of canonical tail gradient); linear quantile',
  raw_record_gradients_saved=False,mean_gradient_saved=False,private_or_selection_or_confirmation_access=False,model_unchanged=True,tail_scales=scales,diagnostics=diag,
  public_basis_path=str(basis.relative_to(ROOT)),public_basis_sha256=sha(basis),
  basis_files={n:dict(sha256=sha(out/n),shape=list(v.shape)) for n,v in (('public_left_q8.pt',q),('public_right_r4.pt',r))},
  source_sha256=sha(Path(__file__)),elapsed_seconds=time.monotonic()-t0,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
 print('GEOMETRY_COMPLETE',out,json.dumps(scales),flush=True)
if __name__=='__main__':main()
