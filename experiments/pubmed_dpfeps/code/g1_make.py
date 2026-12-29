"""G1 configs (design: H32_1022/notes/G1_WT选参与MNLI-large_lr1选参_20261103.md). Public data only.
G1-A  WT (roberta-base) F / Ew / H32 x C0-C3, seed 13, 256 steps; phase-3 PubMed protocol: base LR .002, tail LR
      H32 .00632455532 / Ew .00034741245, schedule multiplier on core AND tail; evaluate public_select at 128/256.
G1-B  MNLI-large lr1+H32: P x {1,2,4} x tail LR {V1,V2} x seeds {13,42}; everything else = phase-22 formal H32-large.
G1-C  MNLI-large H32 old core (= paper Table 3 H32-large config) x 8 seeds.
B/C evaluate public_select + explore_dev at 300/1000. Queue order: blocks of 8 per GPU = 5 large + 3 WT.
Usage: g1_make.py main|smoke"""
import json,sys
from settings import ROOT
from lr_contract import schedule
from g0_rows import large_row,wt_row
V={'V0':0.000790569415,'V1':0.00158113883,'V2':0.00316227766,'V3':0.00632455532}
TAIL0={'F':None,'Ew':.00034741245,'H32':.00632455532}
S8=(7,13,42,99,1234,2026,2027,31337)
def wt(m,c,seed,rid,purpose='matrix',steps=256):
 r=wt_row(m,.002,TAIL0[m],seed,rid,stage='goal_G1',purpose=purpose)
 r.update(schedule=schedule(c,256),candidate=c,steps=steps,planned_horizon=256,evaluation_steps=[128,256] if steps==256 else [steps],evaluation_splits=['public_select'],
          selection_ref='phase-3 PubMed-base protocol (phase3_contract.PM_RULE: common candidate, unrounded equal mean step-256 loss over F/Ew/H32, then C0..C3)')
 return r
def lb(p,v,seed,rid,purpose='matrix'):
 r=large_row('MNLI','lr1',p,seed,rid,stage='goal_G1',purpose=purpose,tail_learning_rate=V[v]);r['candidate']=v;r['logical_arm']=r['actual_variant']=f'H32_lr1_p{p}_{v}';return r
def lc(seed,rid,purpose='matrix'):
 r=large_row('MNLI','none',1.,seed,rid,stage='goal_G1',purpose=purpose);r['logical_arm']=r['actual_variant']='H32_old_large';return r
def main():
 A=[wt(m,c,13,f'G1A_WT_{m}_{c}_R13') for c in ('C0','C1','C2','C3') for m in ('F','Ew','H32')]
 B=[lb(p,v,s,f'G1B_MNLI_RL_lr1_p{p}_{v}_R{s}') for p in (1,2,4) for v in ('V1','V2') for s in (13,42)]
 C=[lc(s,f'G1C_MNLI_RL_H32old_R{s}') for s in S8]
 large=B+C;assert len(A)==12 and len(large)==20
 order=[]
 for g in range(4):order+=large[5*g:5*g+5]+A[3*g:3*g+3]
 out=ROOT/'configs/g1';out.mkdir(parents=True,exist_ok=False)
 for r in order:(out/f"{r['run_id']}.json").write_text(json.dumps(r,indent=1)+'\n')
 (ROOT/'configs/g1_jobs.json').open('x').write(json.dumps([r['run_id'] for r in order],indent=1)+'\n')
 for g in range(4):print('GPU',g,[r['run_id'] for r in order[8*g:8*g+8]])
def smoke():
 out=ROOT/'configs/g1smoke';out.mkdir(parents=True,exist_ok=False);rows=[]
 for c in ('C0','C1','C2','C3'):rows.append(wt('H32',c,13,f'G1T_WT_H32_{c}',purpose='test',steps=3))
 rows.append(wt('Ew','C3',13,'G1T_WT_Ew_C3',purpose='test',steps=3))
 for r in rows:(out/f"{r['run_id']}.json").write_text(json.dumps(r,indent=1)+'\n')
 print([r['run_id'] for r in rows])
if __name__=='__main__':{'main':main,'smoke':smoke}[sys.argv[1]]()
