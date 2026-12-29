"""Public mean-gradient SVD and q90 scales for the large shared tail."""
from pathlib import Path
import time
import torch
from settings import ROOT,data,model,dump,sha,setup_torch
from fields import raw_view
from pubmed_v1.mlm import mlm_record_loss

def orient(x):
    positions=x.abs().argmax(dim=0)
    return x*x[positions,torch.arange(x.shape[1])].sign()

def run():
    setup_torch();torch.cuda.set_device(0)
    output=ROOT/'data/geometry/roberta-large';output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    receipt=dict(status='running',public_only=True,accessed_split='public_basis',completed_records=0,
        source_model_sha256=sha(ROOT/'materials/models/roberta-large/model.safetensors'),
        rule='SVD of unweighted mean canonical shared-vocabulary gradient; left8/right4',
        clipping_scale_rule='0.05/q90(norm of canonical tail gradient); linear quantile',
        raw_record_gradients_saved=False,mean_gradient_saved=False,private_or_selection_or_confirmation_access=False,
        automatic_time_stop=False)
    dump(output/'metadata.json',receipt)
    try:
        records=data('public_basis')
        if len(records)!=64:raise RuntimeError('Direction set must have 64 public records')
        net=model(13);net.eval()
        for p in net.parameters():p.requires_grad_(False)
        weight=net.roberta.embeddings.word_embeddings.weight;weight.requires_grad_(True)
        versions={n:p._version for n,p in net.named_parameters()}
        accumulated=torch.zeros(tuple(weight.shape),dtype=torch.float64,device='cpu');full_norms=[]
        for i,record in enumerate(records):
            loss=mlm_record_loss(net,raw_view(record));gradient,=torch.autograd.grad(loss,(weight,),allow_unused=False)
            if not torch.isfinite(gradient).all():raise RuntimeError('Nonfinite public gradient')
            value=gradient.detach().double().cpu();accumulated.add_(value);full_norms.append(float(value.norm()))
            del loss,gradient,value
            receipt['completed_records']=i+1;dump(output/'metadata.json',receipt)
            if (i+1)%8==0:print(f'PUBLIC_LARGE_DIRECTION {i+1}/64 elapsed={time.monotonic()-started:.1f}s',flush=True)
        accumulated.div_(64);gram=accumulated.T@accumulated
        eig,vectors=torch.linalg.eigh(gram);indices=torch.argsort(eig,descending=True)[:8];eig8=eig[indices]
        if float(eig8[-1])<=0 or not torch.isfinite(eig8).all():raise RuntimeError('Public mean cannot support rank8')
        right8=orient(vectors[:,indices]);q=(accumulated@right8/eig8.sqrt()[None,:]).float().contiguous();r=right8[:,:4].float().contiguous()
        for name,value in [('public_left_q8.pt',q),('public_right_r4.pt',r)]:
            error=float((value.double().T@value.double()-torch.eye(value.shape[1],dtype=torch.float64)).abs().max())
            if error>=1e-5 or not torch.isfinite(value).all():raise RuntimeError('Nonorthonormal public direction')
            torch.save(value,output/name)
        projected_norms=[]
        for i,record in enumerate(records):
            loss=mlm_record_loss(net,raw_view(record));gradient,=torch.autograd.grad(loss,(weight,),allow_unused=False)
            projected=q.double().T@(gradient.detach().double().cpu()@r.double());projected_norms.append(float(projected.norm()))
            del loss,gradient,projected
            if (i+1)%8==0:print(f'PUBLIC_LARGE_Q90 {i+1}/64 elapsed={time.monotonic()-started:.1f}s',flush=True)
        if any(p._version!=versions[n] for n,p in net.named_parameters()):raise RuntimeError('Calibration changed model')
        scales={}
        for m,values in [('H32',projected_norms),('Ew',full_norms)]:
            q90=float(torch.quantile(torch.tensor(values,dtype=torch.float64),.9,interpolation='linear'))
            if not q90>0:raise RuntimeError('Invalid public q90')
            scales[m]=dict(q90_tail_norm=q90,scale=.05/q90,records=64)
        receipt.update(status='complete',elapsed_seconds=time.monotonic()-started,model_unchanged=True,
            shared_input_output_gradient_merged=True,tail_scales=scales,
            public_basis_sha256=sha(ROOT/'data/roberta-large/public_basis.json'),
            basis_files={name:dict(sha256=sha(output/name),shape=list(value.shape)) for name,value in [('public_left_q8.pt',q),('public_right_r4.pt',r)]},
            source_sha256=sha(Path(__file__)),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        dump(output/'metadata.json',receipt);print('PUBLIC_GEOMETRY_COMPLETE '+str(output),flush=True)
    except BaseException as error:
        receipt.update(status='failed_unusable',error_type=type(error).__name__,error=str(error),elapsed_seconds=time.monotonic()-started)
        dump(output/'metadata.json',receipt);raise
if __name__=='__main__':run()
