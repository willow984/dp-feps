"""Exactly 9 PM-large formal repeats and 24 SST-2-base public candidates."""
import math
from settings import ROOT,read_json,sha
from lr_contract import schedule,learning_rate
VERSION='round18_phase2_PMlarge_formal_SST2base_public_20261005_v1'
PM_METHODS=('F','Ew','H32')
SST_METHODS=('F','Ew','H32','DP_ADAM','DP_GRAPE','DP_LORA')
CANDIDATES=('C0','C1','C2','C3')
SST_CENTRES={'F':.002,'Ew':.002,'H32':.002,'DP_ADAM':.0001,'DP_GRAPE':.0003,'DP_LORA':.001}
SST_RULE=['unrounded_step1000_public_document_mean_loss_ascending',
          'unrounded_step1000_public_accuracy_descending','candidate_order_C0_C1_C2_C3']

def make_jobs():
    previous=read_json(ROOT/'records/selection_lock_phase1.json')
    prior_hash=sha(ROOT/'records/selection_lock_phase1.json')
    if previous['status']!='locked' or previous['common_candidate']!='C2' or len(previous['public_results'])!=12:
        raise RuntimeError('Stage-one complete common selection lock required')
    pm=read_json(ROOT/'configs/noise_calibration_PM.json');sst=read_json(ROOT/'configs/noise_calibration_SST2.json')
    public=[];formal=[]
    for task,methods,candidates,seeds,stage,steps,model_name,calibration in (
        ('PM',PM_METHODS,('C2',),(13,42,2026),'formal',256,'roberta-large',pm),
        ('SST2',SST_METHODS,CANDIDATES,(13,),'public',1000,'roberta-base',sst)):
        geometry='data/geometry/roberta-large' if task=='PM' else 'data/geometry/SST2/roberta-base'
        info=read_json(ROOT/geometry/'metadata.json')
        if calibration['status']!='passed' or info['status']!='complete':raise RuntimeError('Incomplete task calibration/geometry')
        for seed in seeds:
            for candidate in candidates:
                for method in methods:
                    row=dict(version=VERSION,run_id=f'{task}_{"RL" if task=="PM" else "RB"}_{method}_{stage}_{candidate}_R{seed}',
                        phase=2,task=task,model_name=model_name,stage=stage,method=method,candidate=candidate,seed=seed,
                        steps=steps,N=1024,q=.25 if task=='PM' else 1/16,divisor=256 if task=='PM' else 64,
                        C=.5,epsilon_target=3,delta=1e-5,sigma=calibration['sigma'],epsilon_upper=calibration['epsilon_upper'],
                        learning_rate=.002 if task=='PM' else SST_CENTRES[method],
                        tail_learning_rate={'H32':.00632455532,'Ew':.00034741245}.get(method),
                        tail_scale=info['tail_scales'][method]['scale'] if method in ('H32','Ew') else 1.,
                        schedule=schedule(candidate,steps),scale_tail_learning_rate=True,dynamic_inventory=True,
                        geometry_dir=geometry,train_split='private_train' if stage=='formal' else 'public_train',
                        evaluation_split='confirmation' if stage=='formal' else 'public_select',
                        confirmation_splits=['confirmation'] if stage=='formal' else [],
                        selection_lock_sha256=prior_hash if task=='PM' else None,
                        from_original_pretrained=True,max_length=128,
                        lora=dict(rank=8,alpha=16,adapter_dropout=0,bias='none',target_modules=['query','value']) if method=='DP_LORA' else None)
                    (public if stage=='public' else formal).append(row)
    return dict(version=VERSION,authorized_phase=2,public=public,formal=formal,
        counts=dict(public=24,formal=9,total=33,updates=26304),SST2_selection_rule=SST_RULE,
        prior_PM_selection_lock_sha256=prior_hash,automatic_next_phase=False,automatic_retry=False,automatic_time_stop=False)

def validate_jobs(plan):
    if plan!=make_jobs():raise RuntimeError('Stage-two matrix/LR/noise/data changed')
    for row in plan['public']+plan['formal']:
        if not math.isfinite(row['sigma']) or row['sigma']<=0 or not 0<row['epsilon_upper']<=3:raise RuntimeError('Noise not calibrated')
        for t in (1,2,100,101,row['steps']):learning_rate(row,t)
    return plan

def splits(row,smoke=False):
    expected=('private_train','confirmation') if row['task']=='PM' and row['stage']=='formal' else ('public_train','public_select')
    if (row['train_split'],row['evaluation_split'])!=expected:raise RuntimeError('Wrong declared data isolation')
    return ('public_train','public_select') if smoke else expected

def choose_sst(results):
    expected={(m,c) for m in SST_METHODS for c in CANDIDATES}
    if len(results)!=24 or {(r['method'],r['candidate']) for r in results}!=expected:raise RuntimeError('All 24 SST-2 endpoints required')
    for r in results:
        if r['task']!='SST2' or r['stage']!='public' or r['steps']!=1000 or r['status']!='complete' or not all(math.isfinite(r[k]) for k in ('loss','accuracy')):
            raise RuntimeError('Invalid SST-2 final public endpoint')
    return {m:min((r for r in results if r['method']==m),key=lambda r:(r['loss'],-r['accuracy'],CANDIDATES.index(r['candidate'])))['candidate'] for m in SST_METHODS}

if __name__=='__main__':
    from settings import dump
    target=ROOT/'configs/jobs_phase2.json'
    if target.exists():raise RuntimeError('Refuse to overwrite jobs')
    dump(target,make_jobs());print('JOBS_LOCKABLE 24 public + 9 formal = 33 / 26304 updates')
