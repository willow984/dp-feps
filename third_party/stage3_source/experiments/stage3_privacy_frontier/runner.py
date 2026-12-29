"""Isolated loop; only reuses historical model, carrier factory and samplers.

The historical Trainer.train/privacy engine path is NOT invoked. This avoids
fixed accumulation, keyed noise, and training-example/loss exports by design.
"""
import argparse
import json
import logging
import os
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, set_seed
from roberta_utils.modeling_roberta import RobertaConfig
from roberta_finetuning_run import (ModelArguments, DynamicDataTrainingArguments,
    DynamicTrainingArguments, MyDataCollatorWithPadding)
from roberta_utils.models import RobertaModelForPromptFinetuning
from roberta_utils.dataset import tokenize_multipart_input, OurInputFeatures
from roberta_utils.trainer import Trainer
from dpgrape.privacy.projected_grad_sample_module import ProjectedGradSampleModule
from experiments.stage3_tail_rms.control import TAIL_NAMES, load_reference, apply_update
from .data import DATA, ROOT, PROJECT, read, sha
from .mechanism import RandomStreams, PoissonCarrierOptimizer
from .accounting import epsilon, reference_epsilon
from . import model_io

MODEL=PROJECT/'DP_GRAPE/roberta_finetuning/models/roberta-base'
GROUPS={'F':('tail_freeze','flat'),'E-H':('tail_exact','flat'),
        'P':('tail_projected','flat'),'C90':('tail_projected','core_guard'),
        'G90':('tail_projected','groupwise')}
TEMPLATE='*cls**sent_0*_It_was*mask*.*sep+*'


def dump(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


class RMSController:
    """Post-noise/Adam controller with checkpointable bounded audit state."""
    def __init__(self,records,reference):
        self.by_id={id(r['parameter']):r['parameter_name'] for r in records if r['parameter_name'] in TAIL_NAMES}
        if len(self.by_id)!=3:raise RuntimeError('Expected 3 canonical tails')
        self.b=load_reference(reference)['b'];self.seen=set();self.max_error=0.

    def handles(self,p):return id(p) in self.by_id

    def apply(self,p,direction,step_size,lr,step):
        key=(int(step),self.by_id[id(p)])
        if key in self.seen:raise RuntimeError('Duplicate RMS write')
        result=apply_update(p,direction,step_size,lr,self.b[key[1]],1.)
        self.max_error=max(self.max_error,result['relative_error']);self.seen.add(key)

    def finalize(self,steps):
        if self.seen!={(s,n) for s in range(1,steps+1) for n in TAIL_NAMES}:
            raise RuntimeError('Incomplete RMS writes')
        return dict(rows=len(self.seen),max_relative_error=self.max_error)


def build_model(seed,device):
    set_seed(seed)
    config=RobertaConfig.from_pretrained(MODEL,num_labels=2,finetuning_task='sst-2',
        num_k=512,dpzero=False,apply_lora=False,lora_alpha=None,lora_r=None)
    m=RobertaModelForPromptFinetuning.from_pretrained(MODEL,config=config)
    m.tie_emb();m.model_args=ModelArguments(str(MODEL),few_shot_type='prompt')
    m.label_word_list=torch.tensor([6587,372],device=device)
    m.to(device)
    return m


def features(path,tok,allow_absent=False):
    tok.model_type='roberta'
    result=[]
    for r in read(path):
        if r['label']=='__ABSENT__':
            if not allow_absent or r['sentence']!='':raise RuntimeError('Invalid null-slot encoding')
            result.append(None);continue
        x=tokenize_multipart_input([r['sentence']],128,tok,task_name='sst-2',
              prompt=True,template=TEMPLATE,label_word_list=[6587,372])
        result.append(OurInputFeatures(**x,label=int(r['label'])))
    return result


def inputs(rows,collate,device):
    return {k:v.to(device) for k,v in collate(rows).items()}


@torch.no_grad()
def evaluate(m, rows, collate, device):
    m.eval(); losses=[]; correct=[]; logits=[]
    for i in range(0,len(rows),4):
        batch=inputs(rows[i:i+4],collate,device)
        output=m(**batch); scores=output[1]
        losses.extend(F.cross_entropy(scores,batch['labels'],reduction='none').cpu().tolist())
        correct.extend((scores.argmax(-1)==batch['labels']).cpu().tolist())
        logits.append(scores.cpu())
    return dict(accuracy=sum(correct)/len(correct),loss=sum(losses)/len(losses)),losses,torch.cat(logits)


def run(a):
    logging.disable(logging.CRITICAL)
    if a.phase=='formal' and a.steps!=200:raise RuntimeError('Formal plan requires 200 logical steps')
    if not torch.cuda.is_available():raise RuntimeError('GPU runner requires CUDA')
    path=Path(a.output);path.mkdir(parents=True,exist_ok=True)
    private=path/'private';private.mkdir(mode=0o700,exist_ok=True);os.chmod(private,0o700)
    plan=json.loads((ROOT/'accountant_plan.json').read_text())
    sigma=plan['targets'][str(a.epsilon)]['sigma']; mode,policy=GROUPS[a.group]
    device='cuda'; m=build_model(a.seed,device)
    initial={n:t.detach().cpu().clone() for n,t in m.state_dict().items()}
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    assert tok.encode(' terrible',add_special_tokens=False)==[6587]
    assert tok.encode(' great',add_special_tokens=False)==[372]
    collate=MyDataCollatorWithPadding(tok)
    train=features(DATA/'k-shot-1k-test/SST-2/512-42/train.tsv',tok,allow_absent=True)
    dev=features(DATA/'k-shot-1k-test/SST-2/512-42/dev.tsv',tok)
    if len(train)!=1024:raise RuntimeError('Public training capacity changed')
    args=DynamicTrainingArguments(output_dir=str(private),do_train=True,report_to=[],
        seed=a.seed,learning_rate=5e-4,weight_decay=0.,lr_scheduler_type='constant',
        per_device_train_batch_size=4,per_device_eval_batch_size=4,gradient_accumulation_steps=1,
        max_steps=a.steps,dpgrape=True,subspace_r=1,subspace_T=100000,
        rank_layout='uniform16',rank_schedule='fixedscale_fixed1',switch_step=100,
        projection_scale_mode='fixed_reference',projection_reference_rank=16,
        private_carrier_mode=mode,private_carrier_strict_contract=True,
        private_carrier_manifest_path=str(path/'carrier_manifest.csv'),
        projected_manifest_path=str(path/'projected_manifest.csv'),
        disable_tqdm=True,save_strategy='no',logging_strategy='no')
    trainer=Trainer(model=m,args=args,train_dataset=train,data_collator=collate)
    trainer.create_optimizer_and_scheduler(a.steps)
    opt=PoissonCarrierOptimizer(trainer.optimizer,sigma=sigma,policy=policy,streams=RandomStreams())
    wrapped=ProjectedGradSampleModule(m,loss_reduction='mean')
    opt.update_projectors('gaussian',seed_generator=torch.Generator().manual_seed(10000+a.seed),
         nested=True,max_rank=24,projection_scale_mode='fixed_reference',projection_reference_rank=16)
    wrapped.update_projectors(opt);trainer._validate_and_write_dpgrape_manifest(wrapped,opt)
    wrapped.remove_hooks();wrapped.add_hooks(loss_reduction='mean')
    rms=None
    if a.group=='E-H' and a.phase!='calibration':
        rms=RMSController(trainer.private_carrier_records,
            ROOT/f'public_calibration/reference_e{a.epsilon}.json')
        opt.original_optimizer.s5_control=rms
    start_step=0; resume=private/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location=device,weights_only=False)
        if state['config']!=vars(a):raise RuntimeError('Resume configuration differs')
        m.load_state_dict(state['model']);opt.original_optimizer.load_state_dict(state['optimizer'])
        wrapped.update_projectors(opt)
        opt.accountant.load_state_dict(state['accountant'])
        start_step=opt.logical_steps=opt.noise_injection_count=state['step']
        trainer.lr_scheduler.load_state_dict(state['scheduler'])
        if rms:rms.seen=set(state['rms']['seen']);rms.max_error=state['rms']['max_error']
    train_rows=dev[:64] if a.phase=='calibration' else train
    # Public calibration always uses all 64 public rows; no private sample.
    # RNG used for noisy public calibration is independently secure too.
    before={n:p.detach().cpu().clone() for n,p in m.named_parameters() if n in TAIL_NAMES} if a.phase=='calibration' else {}
    set_seed(a.seed)  # public dropout/init seed only; CSPRNGs remain independent
    if resume.exists():
        torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.monotonic()
    previous_seconds=state.get('committed_training_seconds',0.) if start_step else 0.
    previous_peak=state.get('peak_allocated_gib',0.) if start_step else 0.
    event_path=path/'events.jsonl';checkpoint_seconds=0.
    with event_path.open('a') as events:
        if start_step:
            events.write(json.dumps(dict(resume_from_step=start_step,fresh_secure_streams=True))+'\n');events.flush()
        for step in range(start_step+1,a.steps+1):
            m.train();opt.begin_batch()
            indices=list(range(64)) if a.phase=='calibration' else opt.streams.sample()
            indices=[j for j in indices if train_rows[j] is not None]
            for pos in range(0,len(indices),4):
                selected=[train_rows[j] for j in indices[pos:pos+4]]
                output=wrapped(**inputs(selected,collate,device))
                loss=output[0]
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite private objective; no value exported')
                loss.backward();opt.accumulate_chunk()
            opt.finish_batch();trainer.lr_scheduler.step()
            events.write(json.dumps(dict(step=step,noise_events=1,accountant_events=1,q=.0625,divisor=64))+'\n');events.flush()
            if step%10==0 or step==a.steps:print(f'S7_PROGRESS group={a.group} epsilon={a.epsilon} step={step}/{a.steps}',flush=True)
            if a.phase=='formal' and (step%50==0 or step==a.steps):
                torch.cuda.synchronize();saving=time.monotonic()
                checkpoint=dict(config=vars(a),step=step,model=m.state_dict(),
                    optimizer=opt.original_optimizer.state_dict(),accountant=opt.accountant.state_dict(),
                    scheduler=trainer.lr_scheduler.state_dict(),cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                    rms=dict(seen=list(rms.seen),max_error=rms.max_error) if rms else None,
                    # CSPRNG streams restart independently on resume; never reuse noise.
                    committed_training_seconds=previous_seconds+time.monotonic()-started-checkpoint_seconds,
                    peak_allocated_gib=max(previous_peak,torch.cuda.max_memory_allocated()/2**30))
                temp=private/'resume.pt.tmp';torch.save(checkpoint,temp);os.chmod(temp,0o600);os.replace(temp,resume)
                checkpoint_seconds+=time.monotonic()-saving
    torch.cuda.synchronize();elapsed=time.monotonic()-started
    peak=max(previous_peak,torch.cuda.max_memory_allocated()/2**30)
    trainer._validate_private_carrier_frozen_checksums_once()
    audit=opt.public_audit();audit.update(actual_epsilon=epsilon(sigma,a.steps),reference_epsilon=reference_epsilon(sigma,a.steps))
    if abs(audit['actual_epsilon']-audit['reference_epsilon'])>1e-5:raise RuntimeError('Final accounting mismatch')
    if a.phase=='calibration':
        b={n:float((p.detach().cpu()-before[n]).double().square().mean().sqrt())/5e-4
           for n,p in m.named_parameters() if n in TAIL_NAMES}
        dump(path/'calibration.json',dict(b=b,source='one_public_batch_64_post_noise_post_adam',sigma=sigma))
    else:
        if rms:dump(path/'rms_audit.json',rms.finalize(a.steps))
        # Model snapshot is final-only; raw training gradients and RNGs never enter it.
        wrapped.remove_hooks()
        dev_metrics,_,reference_logits=evaluate(m,dev,collate,device)
        archive=path/'final_model.xor.zip'
        if archive.exists():
            archive.rename(path/f'final_model.previous_{time.time_ns()}.xor.zip')
        model_io.save(archive,m,initial,dict(seed=a.seed,base_model=str(MODEL),base_sha256=sha(MODEL/'model.safetensors'),
            group=a.group,epsilon=a.epsilon,steps=a.steps,template=TEMPLATE,label_words=[6587,372]))
        # Destroy the updated weights before reconstruction, ensuring this is a real reload.
        m.load_state_dict(initial);model_io.load(archive,m,initial)
        metrics2,_,loaded_logits=evaluate(m,dev,collate,device)
        if not torch.equal(reference_logits,loaded_logits):raise RuntimeError('Reload predictions changed')
        metrics=dict(group=a.group,epsilon_target=a.epsilon,repeat=a.seed,phase=a.phase,
             steps=a.steps,dev=dev_metrics,peak_allocated_gib=peak,
             training_seconds=previous_seconds+elapsed-checkpoint_seconds,
             current_attempt_seconds=elapsed,checkpoint_io_seconds=checkpoint_seconds,
             final_archive_bytes=archive.stat().st_size,reload_bitwise_equal=True,**audit)
        if a.phase=='formal':
            confirm=features(ROOT/'splits/confirmation.tsv',tok)
            metrics['confirmation']=evaluate(m,confirm,collate,device)[0]
            # Membership scores are restricted research diagnostics, not an extra DP release.
            scores={}
            for name in ['members_threshold','members_test','nonmembers_threshold','nonmembers_test']:
                scores[name]=evaluate(m,features(ROOT/f'splits/{name}.tsv',tok),collate,device)[1]
            dump(private/'membership_scores.json',scores)
        dump(path/'metrics.json',metrics)
    dump(path/'validation.json',dict(status='pass',**audit,phase=a.phase,group=a.group))
    if resume.exists():resume.unlink()  # final model verified; remove own private temporary recovery file
    print('S7_RUN_VALIDATED',path,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',choices=list(GROUPS),required=True)
    p.add_argument('--epsilon',type=int,choices=[1,3,6],required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,required=True)
    p.add_argument('--phase',choices=['calibration','smoke','formal'],required=True)
    p.add_argument('--output',required=True)
    run(p.parse_args())
