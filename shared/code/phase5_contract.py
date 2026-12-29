"""Exactly12 formal SST2-large repeats of the sealed stage-four winners."""
import copy,math
from settings import ROOT,read_json,sha
from phase4_contract import METHODS,choose_sst
from phase2_contract import SST_RULE
from lr_contract import learning_rate
VERSION='round18_phase5_SST2large_formal_20261006_v1'
SELECTION='records/phase4_prior/selection_lock_SST2_large_phase4.json'
SEEDS=(13,42,2026)
def prior_selection():
    selection=read_json(ROOT/SELECTION)
    if selection.get('status')!='locked' or selection.get('phase')!=4 or selection.get('task')!='SST2' or selection.get('model_name')!='roberta-large' or selection.get('rule')!=SST_RULE:
        raise RuntimeError('Wrong stage-four selection identity/rule')
    prior=read_json(ROOT/'records/phase4_prior/jobs_phase4.json')
    rows=selection['public_results']
    if len(rows)!=16 or {r['run_id'] for r in rows}!={r['run_id'] for r in prior['public']} or choose_sst(rows)!=selection['winners']:
        raise RuntimeError('Complete16 public endpoints and exact prespecified winners required')
    if selection['jobs_sha256']!=sha(ROOT/'records/phase4_prior/jobs_phase4.json') or selection['static_lock_sha256']!=sha(ROOT/'records/phase4_prior/input_lock_phase4.json'):
        raise RuntimeError('Preceding selection/input identities differ')
    if (ROOT/SELECTION).stat().st_mode&0o222:raise RuntimeError('Public selection must remain readonly')
    if selection['winners']!={'H32':'C3','DP_ADAM':'C2','DP_GRAPE':'C2','DP_LORA':'C2'}:
        raise RuntimeError('Stage-four sealed decision changed')
    return selection,prior
def make_jobs():
    selection,prior=prior_selection();digest=sha(ROOT/SELECTION);rows=[]
    for seed in SEEDS:
        for method in METHODS:
            candidate=selection['winners'][method]
            original=next(r for r in prior['public'] if r['method']==method and r['candidate']==candidate)
            row=copy.deepcopy(original)
            row.update(version=VERSION,phase=5,stage='formal',seed=seed,run_id=f'SST2_RL_{method}_formal_{candidate}_R{seed}',
                train_split='private_train',evaluation_split='confirmation',confirmation_splits=['confirmation'],selection_lock_sha256=digest)
            rows.append(row)
    return dict(version=VERSION,authorized_phase=5,public=[],formal=rows,counts=dict(public=0,formal=12,total=12,updates=12000),
        prior_SST2_selection_lock_sha256=digest,prior_SST2_winners=selection['winners'],
        SST2_selection_rule=SST_RULE,automatic_next_phase=False,automatic_retry=False,automatic_time_stop=False)
def validate_jobs(plan):
    if plan!=make_jobs():raise RuntimeError('Stage-five inherited protocol/matrix changed')
    original={r['run_id']:r for r in read_json(ROOT/'design/experiment_matrix.json')['jobs'] if r['phase']==5}
    if len(original)!=12:raise RuntimeError('Stage-five design count differs')
    for r in plan['formal']:
        method={'DP_ADAM':'DPAdam','DP_GRAPE':'DPGRAPE','DP_LORA':'DPLoRA'}.get(r['method'],r['method'])
        ref=original.get(f'SST2_RL_{method}_formal_SELECTED_R{r["seed"]}')
        if ref is None or any(r[k]!=ref[k] for k in ('task','phase','stage','seed','steps','N','q','delta')):
            raise RuntimeError('Original stage-five design cell differs')
        if not math.isfinite(r['sigma']) or r['sigma']<=0 or not 0<r['epsilon_upper']<=3:raise RuntimeError('Uncalibrated sigma')
        for t in (1,100,101,1000):learning_rate(r,t)
    return plan
def splits(row,smoke=False):
    if row['phase']!=5 or row['stage']!='formal' or row['task']!='SST2' or row['model_name']!='roberta-large' or row['method'] not in METHODS:
        raise RuntimeError('Stage-five formal identity differs')
    if (row['train_split'],row['evaluation_split'],row['confirmation_splits'])!=('private_train','confirmation',['confirmation']):
        raise RuntimeError('Stage-five data routing differs')
    return ('public_train','public_select') if smoke else ('private_train','confirmation')
def get_job(stage,run_id):
    if stage!='formal':raise RuntimeError('Stage-five public searching is not authorized')
    plan=validate_jobs(read_json(ROOT/'configs/jobs_phase5.json'))
    rows=[r for r in plan['formal'] if r['run_id']==run_id]
    if len(rows)!=1:raise RuntimeError('Undeclared stage-five formal job')
    return rows[0]
if __name__=='__main__':
    from settings import dump
    target=ROOT/'configs/jobs_phase5.json'
    if target.exists():raise RuntimeError('Refuse to overwrite stage-five plan')
    dump(target,validate_jobs(make_jobs()));print('STAGE5_JOBS_READY 12 formal / 12000 updates / 0 public')
