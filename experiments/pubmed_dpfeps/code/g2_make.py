"""G2 configs (design: H32_1022/notes/G2_WT正式与MNLI-large判定及SST2PM-large选参_20261104.md).
G2-A  WT formal (user-approved, records/authorization_20261104_G2A.json): F / Ew / H32 at the G1-A common candidate C2,
      seeds 7/13/42/1234/2026, private_train -> confirmation, evaluated once at step 256 (code/g0_formal_train.py).
G2-B  MNLI-large lr1+H32 at the G1-B lock (p4_V2) x 8 seeds, public_train -> public_select + explore_dev (300/1000).
G2-C  SST-2-large (P {1,4} x V {V2,V3}) and PubMed-large (P {1,4} x V {V1,V2}) lr1+H32 x seeds {13,42}; all other values
      = phase-22 formal H32-large rows (SST-2: C3 schedule on core and tail).
Queue order: blocks per GPU = 6 large + 4/4/4/3 WT. Usage: g2_make.py main|queuetest"""
import json,sys,hashlib
from settings import ROOT,read_json,sha
from g0_rows import large_row
from g1_make import wt,V as VG
V=dict(VG,V0=0.000790569415,V3=0.00632455532)
S8=(7,13,42,99,1234,2026,2027,31337);S5=(7,13,42,1234,2026)
AUTH='records/authorization_20261104_G2A.json'
def lockA():
 l=read_json(ROOT/'records/selection_lock_G1_WT.json');assert l['chosen_candidate']=='C2';return l
def lockB():
 l=read_json(ROOT/'records/selection_lock_G1_MNLI_large.json');assert l['chosen']=='p4_V2';return l
def formal_wt(m,seed,rid,steps=256):
 c=lockA()['chosen_candidate'];r=wt(m,c,seed,rid,purpose='formal',steps=steps)
 r.update(stage='formal',purpose='formal',public_data_only=False,train_split='private_train',evaluation_split='confirmation',evaluation_splits=['confirmation'],
  evaluation_steps=[r['steps']],authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),scope='goal_claude_gpu0123_formal_G2A',
  selection_ref='records/selection_lock_G1_WT.json',selection_sha256=sha(ROOT/'records/selection_lock_G1_WT.json'))
 r.pop('auxiliary_split',None);return r
def b(seed,rid,purpose='matrix',steps=1000):
 l=lockB();r=large_row('MNLI','lr1',float(l['chosen_p_lr_multiplier']),seed,rid,stage='goal_G2',purpose=purpose,tail_learning_rate=l['chosen_tail_learning_rate'])
 r.update(candidate='V2',logical_arm='H32_lr1_p4_V2_large',actual_variant='H32_lr1_p4_V2_large',selection_ref='records/selection_lock_G1_MNLI_large.json',selection_sha256=sha(ROOT/'records/selection_lock_G1_MNLI_large.json'))
 if steps!=1000:r.update(steps=steps,evaluation_steps=[steps])
 return r
def c(task,p,v,seed,rid,purpose='matrix',steps=None):
 r=large_row(task,'lr1',float(p),seed,rid,stage='goal_G2',purpose=purpose,tail_learning_rate=V[v]);r.update(candidate=v,logical_arm=f'H32_lr1_p{p}_{v}_large',actual_variant=f'H32_lr1_p{p}_{v}_large')
 if steps:r.update(steps=steps,evaluation_steps=[steps])
 return r
CV={'SST2':('V2','V3'),'PM':('V1','V2')}
def main():
 A=[formal_wt(m,s,f'G2A_WT_{m}_C2_R{s}') for s in S5 for m in ('F','Ew','H32')]
 B=[b(s,f'G2B_MNLI_RL_lr1_p4_V2_R{s}') for s in S8]
 C=[c(t,p,v,s,f'G2C_{t}_RL_lr1_p{p}_{v}_R{s}') for t in ('SST2','PM') for p in (1,4) for v in CV[t] for s in (13,42)]
 large=B+C;assert len(A)==15 and len(large)==24
 order=[];na=(4,4,4,3);k=0
 for g in range(4):order+=large[6*g:6*g+6]+A[k:k+na[g]];k+=na[g]
 out=ROOT/'configs/g2';out.mkdir(parents=True,exist_ok=False)
 for r in order:(out/f"{r['run_id']}.json").write_text(json.dumps(r,indent=1)+'\n')
 (ROOT/'configs/g2_jobs.json').open('x').write(json.dumps([r['run_id'] for r in order],indent=1)+'\n')
 bounds=[0,10,20,30,39]
 for g in range(4):print('GPU',g,[r['run_id'] for r in order[bounds[g]:bounds[g+1]]])
def queuetest():
 """Run through the modified queue with GOAL_FORMAL_DRY=1: one WT formal row of each arm (dry: public data only),
 one MNLI-large, one SST-2-large (C3) and one PubMed-large row, 3 steps each, purpose=test."""
 rows=[]
 for m in ('F','Ew','H32'):
  r=formal_wt(m,13,f'G2T_WT_{m}_formal',steps=3);rows.append(r)
 rows.append(dict(b(13,'G2T_MNLI_RL_lr1_p4_V2',purpose='test',steps=3),stage='goal_G2'))
 rows.append(c('SST2',4,'V3',13,'G2T_SST2_RL_lr1_p4_V3',purpose='test',steps=3))
 rows.append(c('PM',1,'V2',13,'G2T_PM_RL_lr1_p1_V2',purpose='test',steps=3))
 out=ROOT/'configs/g2t';out.mkdir(parents=True,exist_ok=False)
 for r in rows:(out/f"{r['run_id']}.json").write_text(json.dumps(r,indent=1)+'\n')
 (ROOT/'configs/g2t_jobs.json').open('x').write(json.dumps([r['run_id'] for r in rows],indent=1)+'\n');print([r['run_id'] for r in rows])
if __name__=='__main__':{'main':main,'queuetest':queuetest}[sys.argv[1]]()
