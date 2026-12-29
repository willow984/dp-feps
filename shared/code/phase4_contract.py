"""Fixed16 public SST2-large candidates; no private/formal jobs in this phase."""
import math
from settings import ROOT,read_json,sha
from phase2_contract import SST_CENTRES,SST_RULE,CANDIDATES
from lr_contract import schedule,learning_rate
METHODS=('H32','DP_ADAM','DP_GRAPE','DP_LORA')
VERSION='round18_phase4_SST2large_public_20261005_v1'
SELECTION='results/selection_lock_SST2_large_phase4.json'
def make_jobs():
    calibration=read_json(ROOT/'configs/noise_calibration_SST2.json')
    info=read_json(ROOT/'data/geometry/SST2/roberta-large/metadata.json')
    if calibration['status']!='passed' or info['status']!='complete' or info['model_name']!='roberta-large':raise RuntimeError('SST2-large geometry/calibration incomplete')
    public=[]
    for candidate in CANDIDATES:
        for method in METHODS:
            public.append(dict(version=VERSION,run_id=f'SST2_RL_{method}_public_{candidate}_R13',phase=4,task='SST2',model_name='roberta-large',
                stage='public',method=method,candidate=candidate,seed=13,steps=1000,N=1024,q=1/16,divisor=64,C=.5,epsilon_target=3,delta=1e-5,
                sigma=calibration['sigma'],epsilon_upper=calibration['epsilon_upper'],learning_rate=SST_CENTRES[method],
                tail_learning_rate=.00632455532 if method=='H32' else None,tail_scale=info['tail_scales']['H32']['scale'] if method=='H32' else 1.,
                schedule=schedule(candidate,1000),scale_tail_learning_rate=True,dynamic_inventory=True,
                geometry_dir='data/geometry/SST2/roberta-large',train_split='public_train',evaluation_split='public_select',
                confirmation_splits=[],selection_lock_sha256=None,from_original_pretrained=True,max_length=128,
                lora=dict(rank=8,alpha=16,adapter_dropout=0,bias='none',target_modules=['query','value']) if method=='DP_LORA' else None))
    return dict(version=VERSION,authorized_phase=4,public=public,formal=[],counts=dict(public=16,formal=0,total=16,updates=16000),
        SST2_selection_rule=SST_RULE,automatic_next_phase=False,automatic_retry=False,automatic_time_stop=False)
def validate_jobs(plan):
    if plan!=make_jobs():raise RuntimeError('Stage-four matrix/LR/noise/data changed')
    matrix=read_json(ROOT/'design/experiment_matrix.json')
    original={r['run_id'] for r in matrix['jobs'] if r['phase']==4}
    actual={r['run_id'].replace('DP_ADAM','DPAdam').replace('DP_GRAPE','DPGRAPE').replace('DP_LORA','DPLoRA') for r in plan['public']}
    if len(original)!=16 or original!=actual:raise RuntimeError('Stage-four design cells differ')
    for row in plan['public']:
        if not math.isfinite(row['sigma']) or row['sigma']<=0 or not 0<row['epsilon_upper']<=3:raise RuntimeError('Noise not calibrated')
        for t in (1,2,100,101,1000):learning_rate(row,t)
    return plan
def splits(row,smoke=False):
    if row['phase']!=4 or row['task']!='SST2' or row['model_name']!='roberta-large' or row['method'] not in METHODS or row['stage']!='public' or row['train_split']!='public_train' or row['evaluation_split']!='public_select' or row['confirmation_splits']:
        raise RuntimeError('Stage-four public-only isolation differs')
    return 'public_train','public_select'
def get_job(stage,run_id):
    if stage!='public':raise RuntimeError('Stage-four cannot run private/formal jobs')
    plan=validate_jobs(read_json(ROOT/'configs/jobs_phase4.json'))
    rows=[r for r in plan['public'] if r['run_id']==run_id]
    if len(rows)!=1:raise RuntimeError('Unknown stage-four run')
    return rows[0]
def choose_sst(results):
    if len(results)!=16 or {(r['method'],r['candidate']) for r in results}!={(m,c) for m in METHODS for c in CANDIDATES}:raise RuntimeError('All16 complete endpoints required')
    for r in results:
        if r['task']!='SST2' or r['stage']!='public' or r['model_name']!='roberta-large' or r['steps']!=1000 or r['seed']!=13 or r['status']!='complete' or not all(math.isfinite(r[k]) for k in ('loss','accuracy')):raise RuntimeError('Invalid final public endpoint')
    return {m:min((r for r in results if r['method']==m),key=lambda r:(r['loss'],-r['accuracy'],CANDIDATES.index(r['candidate'])))['candidate'] for m in METHODS}
if __name__=='__main__':
    from settings import dump
    target=ROOT/'configs/jobs_phase4.json'
    if target.exists():raise RuntimeError('Refuse to overwrite stage-four plan')
    plan=validate_jobs(make_jobs());dump(target,plan);print('STAGE4_JOBS_READY 16 public / 16000 updates / 0 formal')

