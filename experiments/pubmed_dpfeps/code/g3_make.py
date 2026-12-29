"""G3 configs (design: H32_1022/notes/G3_lr1+H32完整方案正式验证与基线补种子_20261104.md; approval records/authorization_20261104_G3.json).
G3H  lr1 + H32 formal, 6 cells x seeds 7/13/42/1234/2026 (code/g0_formal_train.py; private_train -> confirmation at the final step).
     Base: the round-1 row builder (r1_rows.row) with the base locks; large: g0_rows.large_row with the G1/G2 locks.
G3B  baseline seeds 7 and 1234 for DP-Adam / DP-GRAPE / DP-LoRA in the same 6 cells: the original formal R13 config.json,
     only seed and run_id changed, run by the original phase code (code/g3_legacy_run.py on g3_legacy/<P>).
Every job carries est_mem_gb (from the dry runs, records/G3_dry_memory.json) for the memory-aware queue.
Usage: g3_make.py main"""
import json,math,sys
from settings import ROOT,read_json,sha
from r1_rows import row as r1_row
from g0_rows import large_row
AUTH='records/authorization_20261104_G3.json';BASE=ROOT.parent
S5=(7,13,42,1234,2026);NEW=(7,1234)
V={'V0':0.000790569415,'V1':0.00158113883,'V2':0.00316227766,'V3':0.00632455532}
def lock(name,key):l=read_json(ROOT/f'records/{name}');return l,l[key]
def h_locks():
 r2s,vs=lock('selection_lock_R2_SST2.json','chosen_candidate');r2m,vm=lock('selection_lock_R2_MNLI.json','chosen_candidate')
 g1,cm=lock('selection_lock_G1_MNLI_large.json','chosen');g2s,cs=lock('selection_lock_G2_SST2_large.json','chosen');g2p,cp=lock('selection_lock_G2_PM_large.json','chosen')
 assert (vs,vm,cm,cs,cp)==('V1','V2','p4_V2','p1_V3','p4_V1'),(vs,vm,cm,cs,cp)
 return {('PM','RB'):(1,'V2','r1_rows.py PubMed fixed config (R1: P x1, phase-22 formal V2)',None),
         ('SST2','RB'):(1,'V1','C4 (reports/C4_select.json) + selection_lock_R2_SST2.json','records/selection_lock_R2_SST2.json'),
         ('MNLI','RB'):(4,'V2','C4 (reports/C4_select.json) + selection_lock_R2_MNLI.json','records/selection_lock_R2_MNLI.json'),
         ('PM','RL'):(4,'V1','selection_lock_G2_PM_large.json','records/selection_lock_G2_PM_large.json'),
         ('SST2','RL'):(1,'V3','selection_lock_G2_SST2_large.json','records/selection_lock_G2_SST2_large.json'),
         ('MNLI','RL'):(4,'V2','selection_lock_G1_MNLI_large.json','records/selection_lock_G1_MNLI_large.json')}
def h_row(task,size,seed):
 p,v,ref,path=h_locks()[(task,size)];rid=f'G3H_{task}_{size}_lr1_p{p}_{v}_R{seed}'
 if size=='RB':r=r1_row(task,'H32','lr1',float(p),seed,rid,stage='formal',purpose='formal')
 else:r=large_row(task,'lr1',float(p),seed,rid,stage='formal',purpose='formal')
 r.update(tail_learning_rate=V[v],candidate=v,p_lr_multiplier=float(p),logical_arm=f'H32_lr1_p{p}_{v}',actual_variant=f'H32_lr1_p{p}_{v}',
  stage='formal',purpose='formal',public_data_only=False,train_split='private_train',evaluation_split='confirmation',evaluation_splits=['confirmation'],
  evaluation_steps=[r['steps']],auxiliary_split='confirmation_mismatched' if task=='MNLI' else None,authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),
  scope='goal_claude_gpu0123_formal_G3',phase='goal_claude_G3',unit='G3H',selection_ref=ref,selection_sha256=sha(ROOT/path) if path else None,cell=f'{task}_{size}',arm='lr1+H32')
 return r
LEGACY=[('P3','SST2_RB_DP_ADAM_formal_C1','DP-Adam'),('P3','SST2_RB_DP_GRAPE_formal_C2','DP-GRAPE'),('P3','SST2_RB_DP_LORA_formal_C2','DP-LoRA'),
 ('P5','SST2_RL_DP_ADAM_formal_C2','DP-Adam'),('P5','SST2_RL_DP_GRAPE_formal_C2','DP-GRAPE'),('P5','SST2_RL_DP_LORA_formal_C2','DP-LoRA'),
 ('P6','MNLI_RB_DP_ADAM_formal_C0','DP-Adam'),('P6','MNLI_RB_DP_GRAPE_formal_C0','DP-GRAPE'),('P6','MNLI_RB_DP_LORA_formal_C3','DP-LoRA'),
 ('P9','MNLI_RL_DP_ADAM_formal_C0','DP-Adam'),('P9','MNLI_RL_DP_GRAPE_formal_C0','DP-GRAPE'),('P9','MNLI_RL_DP_LORA_formal_C1','DP-LoRA'),
 ('P16','P16_E_PM_RB_DP_Adam_formal_C3_NA','DP-Adam'),('P15','P15_A_PM_RB_G_Ew_formal_C1_NA','DP-GRAPE'),('P15','P15_A_PM_RB_L_F_formal_C3_NA','DP-LoRA'),
 ('P16','P16_F_PM_RL_DP_Adam_formal_C1_NA','DP-Adam'),('P15','P15_B_PM_RL_G_Ew_formal_C2_NA','DP-GRAPE'),('P15','P15_B_PM_RL_L_F_formal_C1_NA','DP-LoRA')]
def b_row(P,prefix,method,seed):
 src=BASE/json.load(open(ROOT/f'records/G3_legacy_copy_{P}.json'))['source'].split('/')[-1]/'results/formal'/f'{prefix}_R13'/'config.json'
 orig=json.load(open(src));row=dict(orig,seed=seed,run_id=f'G3B_{prefix}_R{seed}')
 assert orig['stage']=='formal' and orig['seed']==13 and orig['train_split']=='private_train' and orig['evaluation_split']=='confirmation'
 task='PM' if '_PM_' in prefix else prefix.split('_')[0];size='RL' if '_RL_' in prefix else 'RB'
 return dict(run_id=row['run_id'],stage='formal_legacy',purpose='formal',phase=P,method=method,cell=f'{task}_{size}',arm=method,
  source_config=str(src),source_config_sha256=sha(src),changed_keys=['seed','run_id'],authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),row=row)
def mem(cfg,runs):
 """est_mem_gb = ceil(1.1 x max nvidia-smi memory of the dry run of the same (cell, arm) + 0.3 GB); the queue adds a 3 GiB margin."""
 k=[r for r in runs.values() if r['cell']==cfg['cell'] and r['arm']==cfg['arm']];assert len(k)==1 and k[0]['exit']==0 and k[0]['peak_nvsmi_mib']>0
 return math.ceil(1.1*k[0]['peak_nvsmi_mib']/1024+0.3)
def main():
 H=[h_row(t,s,seed) for t in ('PM','SST2','MNLI') for s in ('RB','RL') for seed in S5]
 B=[b_row(P,pre,m,seed) for P,pre,m in LEGACY for seed in NEW]
 assert len(H)==30 and len(B)==36 and len({c['run_id'] for c in H+B})==66
 runs=read_json(ROOT/'records/G3_dry_memory.json')['runs']
 for c in H+B:c['est_mem_gb']=mem(c,runs)
 # long and heavy jobs first (large classification, then large PubMed, then base), interleaving arms
 def key(c):
  task,size=c['cell'].split('_');return (0 if size=='RL' else 1,0 if task!='PM' else 1,-(c['est_mem_gb'] or 0))
 order=sorted(H+B,key=key)
 out=ROOT/'configs/g3';out.mkdir(parents=True,exist_ok=False)
 for c in order:(out/f"{c['run_id']}.json").write_text(json.dumps(c,indent=1)+'\n')
 (ROOT/'configs/g3_jobs.json').open('x').write(json.dumps([c['run_id'] for c in order],indent=1)+'\n')
 print(len(order),'configs; missing memory estimates:',sum(c['est_mem_gb'] is None for c in order))
def drycfg():
 """One seed-7 config per (cell, arm) for the dry runs (24 = 6 lr1 + 18 baselines); identical rows to main."""
 rows=[h_row(t,s,7) for t in ('PM','SST2','MNLI') for s in ('RB','RL')]+[b_row(P,pre,m,7) for P,pre,m in LEGACY]
 out=ROOT/'configs/g3dry';out.mkdir(parents=True,exist_ok=False)
 for c in rows:(out/f"{c['run_id']}.json").write_text(json.dumps(c,indent=1)+'\n')
 print(len(rows),'dry configs')
if __name__=='__main__':{'main':main,'drycfg':drycfg}[sys.argv[1]]()
