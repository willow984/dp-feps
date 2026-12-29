"""Same public shared-gradient SVD/q90 recipe, with the SST-2 objective."""
from pathlib import Path
import time
import torch
from settings import ROOT,data,model,dump,sha,setup_torch,OLD
from classification import record_loss
from prepare_phase1_geometry import orient

def run():
    setup_torch();torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(1.,24*2**30/torch.cuda.get_device_properties(0).total_memory),0)
    output=ROOT/'data/geometry/SST2/roberta-large';output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();receipt=dict(status='running',task='SST2',model_name='roberta-large',public_only=True,
        accessed_split='public_basis',completed_records=0,source_model_sha256=sha(ROOT/'materials/models/roberta-large/model.safetensors'),
        rule='SVD of mean canonical shared-vocabulary gradient; left8/right4',clipping_scale_rule='.05/q90(linear)',
        raw_record_gradients_saved=False,mean_gradient_saved=False,private_or_selection_or_confirmation_access=False)
    dump(output/'metadata.json',receipt)
    try:
        records=data('public_basis','roberta-large','SST2')
        if len(records)!=64:raise RuntimeError('Direction set must be 64 public records')
        net=model(13,model_name='roberta-large');net.eval()
        for p in net.parameters():p.requires_grad_(False)
        weight=net.roberta.embeddings.word_embeddings.weight;weight.requires_grad_(True)
        versions={n:p._version for n,p in net.named_parameters()};shape=tuple(weight.shape)
        accumulated=torch.zeros(shape,dtype=torch.float64,device='cpu');full_norms=[]
        for i,r in enumerate(records):
            loss=record_loss(net,r);gradient,=torch.autograd.grad(loss,(weight,),allow_unused=False)
            if not torch.isfinite(gradient).all():raise RuntimeError('Nonfinite public gradient')
            value=gradient.detach().double().cpu();accumulated.add_(value);full_norms.append(float(value.norm()))
            del loss,gradient,value;receipt['completed_records']=i+1;dump(output/'metadata.json',receipt)
            if (i+1)%8==0:print(f'SST2_PUBLIC_DIRECTION {i+1}/64 elapsed={time.monotonic()-started:.1f}s',flush=True)
        accumulated.div_(64);gram=accumulated.T@accumulated
        eig,vectors=torch.linalg.eigh(gram);indices=torch.argsort(eig,descending=True)[:8];eig8=eig[indices]
        if float(eig8[-1])<=0:raise RuntimeError('Public mean rank insufficient')
        right8=orient(vectors[:,indices]);q=(accumulated@right8/eig8.sqrt()[None,:]).float().contiguous();r=right8[:,:4].float().contiguous()
        for name,value in [('public_left_q8.pt',q),('public_right_r4.pt',r)]:
            error=float((value.double().T@value.double()-torch.eye(value.shape[1],dtype=torch.float64)).abs().max())
            if error>=1e-5 or not torch.isfinite(value).all():raise RuntimeError('Nonorthonormal public direction')
            torch.save(value,output/name)
        projected_norms=[]
        for i,record in enumerate(records):
            loss=record_loss(net,record);gradient,=torch.autograd.grad(loss,(weight,),allow_unused=False)
            projected=q.double().T@(gradient.detach().double().cpu()@r.double());projected_norms.append(float(projected.norm()))
            del loss,gradient,projected
            if (i+1)%8==0:print(f'SST2_PUBLIC_Q90 {i+1}/64 elapsed={time.monotonic()-started:.1f}s',flush=True)
        if any(p._version!=versions[n] for n,p in net.named_parameters()):raise RuntimeError('Geometry modified original model')
        scales={}
        for method,values in [('H32',projected_norms),('Ew',full_norms)]:
            q90=float(torch.quantile(torch.tensor(values,dtype=torch.float64),.9,interpolation='linear'))
            if not q90>0:raise RuntimeError('Invalid public q90')
            scales[method]=dict(q90_tail_norm=q90,scale=.05/q90,records=64)
        receipt.update(status='complete',elapsed_seconds=time.monotonic()-started,model_unchanged=True,shared_input_output_gradient_merged=True,
            tail_scales=scales,public_basis_sha256=sha(ROOT/'data/SST2/roberta-large/public_basis.json'),
            basis_files={name:dict(sha256=sha(output/name),shape=list(value.shape)) for name,value in [('public_left_q8.pt',q),('public_right_r4.pt',r)]},
            source_sha256=sha(Path(__file__)),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        dump(output/'metadata.json',receipt);print('SST2_PUBLIC_GEOMETRY_COMPLETE',flush=True)
    except BaseException as error:
        receipt.update(status='failed_unusable',error_type=type(error).__name__,error=str(error));dump(output/'metadata.json',receipt);raise
if __name__=='__main__':run()
