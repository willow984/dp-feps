"""G4C configs (design: H32_1022/notes/G4C_表4-base补全_SST2与MNLI隐私预算扫描_20261105.md; approval
records/authorization_20261105_G4C.json). RoBERTa-base only; 140 formal jobs; seeds 7/13/42/1234/2026.
G4CH  lr1 + H32 (full scheme): g3_make.h_row(task,'RB',seed) with sigma / epsilon_upper / receipt replaced; SST-2, MNLI x eps 1, 8.
G4CF  lr1 + F (same learnable core, frozen vocabulary): r1_rows F/lr1 row + formal fields; SST-2, MNLI x eps 1, orig, 8.
G4CL  original phase code (g3_legacy_run.py): g3_make.b_row (original formal R13 config) with seed, run_id, sigma, epsilon_upper,
      receipt (+ epsilon_target) replaced; phase 3 (SST-2 baselines, SST-2 / PubMed fixed-core H32) and phase 6 (MNLI) x eps 1, 8.
Difference checks are enforced here (assertions) and printed by 'diffcheck'.
Every job carries est_mem_gb = ceil(1.1 x dry-run nvidia-smi peak + 0.3): G3 dry runs (full scheme and baselines, memory does not
depend on sigma) or the G4C dry runs (frozen vocabulary, fixed-core H32).
Usage: g4c_make.py dry | diffcheck | queuetest | main"""
import copy,json,math,sys
from settings import ROOT,read_json,sha
from r1_rows import row as r1_row
import g3_make as G3
AUTH='records/authorization_20261105_G4C.json'
S5=(7,13,42,1234,2026)
P_MULT={'SST2':1,'MNLI':4}
RECEIPT={('SST2','1'):'records/accounting_SST2_eps1_G4C.json',('SST2','8'):'records/accounting_SST2_eps8_G4C.json',
         ('MNLI','1'):'records/accounting_MNLI_eps1_G4C.json',('MNLI','8'):'records/accounting_MNLI_eps8_G4C.json',
         ('SST2','orig'):'records/source_accounting_SST2.json',('MNLI','orig'):'records/source_accounting_MNLI.json'}
EPS_UPPER={'1':1.0,'8':8.0}
LEG=[('P3','SST2_RB_DP_ADAM_formal_C1','DP-Adam'),('P3','SST2_RB_DP_GRAPE_formal_C2','DP-GRAPE'),('P3','SST2_RB_DP_LORA_formal_C2','DP-LoRA'),
     ('P6','MNLI_RB_DP_ADAM_formal_C0','DP-Adam'),('P6','MNLI_RB_DP_GRAPE_formal_C0','DP-GRAPE'),('P6','MNLI_RB_DP_LORA_formal_C3','DP-LoRA'),
     ('P3','PM_RB_H32_formal_C2','H32_fixed'),('P3','SST2_RB_H32_formal_C2','H32_fixed'),('P6','MNLI_RB_H32_formal_C1','H32_fixed')]
CORE_KEYS=('learning_rate','schedule','bias_lr_multiplier','C','sigma','q','N','divisor','steps','core_extra','p_lr_multiplier','p_normalize',
           'planned_horizon','model_name','delta','seed','task','train_split','evaluation_split','auxiliary_split','epsilon_upper','stage','purpose')
H_ALLOWED={'run_id','authorization','authorization_sha256','scope','phase','unit','sigma','epsilon_upper','accounting_receipt_path',
           'accounting_receipt_sha256','epsilon_target'}
F_ALLOWED={'method','variant','tail_learning_rate','tail_scale','candidate','logical_arm','actual_variant','selection_ref','selection_sha256',
           'run_id','unit','arm'}
def diff(a,b):return sorted(k for k in set(a)|set(b) if a.get(k,'<missing>')!=b.get(k,'<missing>'))
def eps_fields(task,e):
 p=RECEIPT[(task,e)];a=read_json(ROOT/p);assert a['status']=='passed'
 if e=='orig':return dict(accounting_receipt_path=p,accounting_receipt_sha256=sha(ROOT/p),epsilon_target='orig')
 assert a['epsilon_upper']<=EPS_UPPER[e] and a['task']==task
 return dict(sigma=a['sigma'],epsilon_upper=EPS_UPPER[e],accounting_receipt_path=p,accounting_receipt_sha256=sha(ROOT/p),epsilon_target=float(e))
def tag(r):r.update(authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),scope='goal_claude_gpu01_formal_G4C',phase='goal_claude_G4C');return r
def ch_row(task,e,seed,steps=None):
 base=G3.h_row(task,'RB',seed);p=P_MULT[task];v=base['candidate']
 r=tag(dict(base,run_id=f'G4CH_{task}_RB_e{e}_lr1_p{p}_{v}_R{seed}',unit='G4CH',**eps_fields(task,e)))
 d=set(diff(base,r));assert d<=H_ALLOWED,d-H_ALLOWED
 if steps:r.update(steps=steps,evaluation_steps=[steps])
 return r
def formal(r,unit):
 r.update(stage='formal',purpose='formal',public_data_only=False,train_split='private_train',evaluation_split='confirmation',evaluation_splits=['confirmation'],
  evaluation_steps=[r['steps']],auxiliary_split='confirmation_mismatched' if r['task']=='MNLI' else None,unit=unit)
 return tag(r)
def cf_row(task,e,seed,steps=None):
 p=P_MULT[task];rid=f'G4CF_{task}_RB_e{e}_lr1F_p{p}_R{seed}'
 r=formal(r1_row(task,'F','lr1',float(p),seed,rid,stage='formal',purpose='formal'),'G4CF')
 r.update(cell=f'{task}_RB',arm='lr1+F',p_lr_multiplier=float(p),logical_arm=f'F_lr1_p{p}',actual_variant=f'F_lr1_p{p}',
  selection_ref='same core as the G3-H full-scheme row (r1_rows: P multiplier and core LR), vocabulary frozen',selection_sha256=None,**eps_fields(task,e))
 # must equal the full-scheme row of the same task / budget / seed in every core and privacy field
 ref=ch_row(task,e,seed) if e!='orig' else tag(dict(G3.h_row(task,'RB',seed),**eps_fields(task,'orig')))
 for k in CORE_KEYS:assert r.get(k,'<missing>')==ref.get(k,'<missing>'),(k,r.get(k),ref.get(k))
 d=set(diff(ref,r))-F_ALLOWED-{'cell'};assert not d,d
 if steps:r.update(steps=steps,evaluation_steps=[steps])
 return r
def cl_row(P,prefix,arm,e,seed):
 c=G3.b_row(P,prefix,arm,seed);task=c['cell'].split('_')[0]
 rec=read_json(ROOT/'records/G4C_legacy_receipts.json')['receipts'][f'{P}_{task}_eps{e}'];assert sha(ROOT/rec['path'])==rec['sha256']
 rid=f'G4CL_e{e}_{prefix}_R{seed}';orig=c['row']
 row=dict(orig,run_id=rid,sigma=rec['sigma'],epsilon_upper=EPS_UPPER[e],accounting_receipt_path=rec['copy_relative'],accounting_receipt_sha256=rec['sha256'])
 ck=['seed','run_id','sigma','epsilon_upper','accounting_receipt_path','accounting_receipt_sha256']
 if 'epsilon_target' in orig:row['epsilon_target']=float(e);ck.append('epsilon_target')
 c.update(run_id=rid,row=row,changed_keys=ck,authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),arm=arm,epsilon_target=float(e),unit='G4CL')
 return c
def all_rows():
 H=[ch_row(t,e,s) for t in ('SST2','MNLI') for e in ('1','8') for s in S5]
 F=[cf_row(t,e,s) for t in ('SST2','MNLI') for e in ('1','orig','8') for s in S5]
 L=[cl_row(P,pre,a,e,s) for P,pre,a in LEG for e in ('1','8') for s in S5]
 assert len(H)==20 and len(F)==30 and len(L)==90 and len({r['run_id'] for r in H+F+L})==140
 return H,F,L
# ---- memory estimates for the queue gate
def est(peak_mib):return math.ceil(1.1*peak_mib/1024+0.3)
def mem_key(c):return f"{c['cell']}|{c['arm']}"
def mem_table():
 t={};g3=read_json(ROOT/'records/G3_dry_memory.json')['runs']
 for r in g3.values():
  if r['cell'] in ('SST2_RB','MNLI_RB'):t[f"{r['cell']}|{r['arm']}"]=est(r['peak_nvsmi_mib'])
 for r in read_json(ROOT/'records/G4C_dry_memory.json')['runs'].values():
  assert r['exit']==0 and r['peak_nvsmi_mib']>0;k=r['key'];t[k]=max(t.get(k,0),est(r['peak_nvsmi_mib']))
 return t
def write(name,rows):
 out=ROOT/f'configs/{name}';out.mkdir(parents=True,exist_ok=False)
 for r in rows:(out/f"{r['run_id']}.json").write_text(json.dumps(r,indent=1)+'\n')
 (ROOT/f'configs/{name}_jobs.json').open('x').write(json.dumps([r['run_id'] for r in rows],indent=1)+'\n');print(name,len(rows),'configs')
def dry():
 """13 dry configs (public data): G4CH SST2 eps1 / MNLI eps8; G4CF SST2 orig / MNLI eps1; G4CL each of the 9 prefixes (eps 1/8 alternating)."""
 rows=[ch_row('SST2','1',7,steps=5),ch_row('MNLI','8',7,steps=5),cf_row('SST2','orig',7,steps=5),cf_row('MNLI','1',7,steps=5)]
 rows+=[cl_row(P,pre,a,('1','8')[i%2],7) for i,(P,pre,a) in enumerate(LEG)]
 for r in rows:r['dry_key']=mem_key(r)
 write('g4cdry',rows)
def diffcheck():
 H,F,L=all_rows();h=H[0];base=G3.h_row(h['task'],'RB',h['seed'])
 print('G4CH vs G3 h_row:',diff(base,h))
 f=F[0];print('G4CF vs G4CH (same task/eps/seed):',diff(ch_row(f['task'],'1',f['seed']),f))
 import importlib.util
 spec=importlib.util.spec_from_file_location('w',ROOT/'code/g3_legacy_run.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
 out=[(c['run_id'],w.check_changes(c,c['row'],w.GOAL/'g3_legacy'/c['phase'])) for c in L]
 assert all(b and b['sigma']==c['row']['sigma'] for (rid,b),c in zip(out,L));print('G4CL check_changes: all',len(L),'pass; e.g.',out[0])
def queuetest():
 """Three rows through the queue (run with GOAL_FORMAL_DRY=1 G3_LEGACY_DRY=1): G4CH, G4CF (3 steps, dry) and one G4CL (dry benchmark)."""
 rows=[ch_row('MNLI','1',7,steps=3),cf_row('SST2','8',7,steps=3),cl_row('P6','MNLI_RB_H32_formal_C1','H32_fixed','8',7)]
 rows[0]['run_id']='G4CH_QTEST';rows[1]['run_id']='G4CF_QTEST';rows[2]['run_id']=rows[2]['row']['run_id']='G4CL_QTEST_e8_MNLI_H32'
 t=mem_table()
 for r in rows:r['est_mem_gb']=t[mem_key(r)]
 write('g4cq',rows)
def main():
 H,F,L=all_rows();t=mem_table()
 for r in H+F+L:r['est_mem_gb']=t[mem_key(r)]
 # heaviest first: MNLI before SST-2 before PubMed; within a task the legacy jobs (DP-Adam first), then goal-engine rows
 rank={'DP-Adam':0,'DP-GRAPE':1,'H32_fixed':2,'DP-LoRA':3,'lr1+H32':4,'lr1+F':5}
 order=sorted(H+F+L,key=lambda r:({'MNLI':0,'SST2':1,'PM':2}[r['cell'].split('_')[0]],rank[r['arm']],-r['est_mem_gb']))
 write('g4c',order)
if __name__=='__main__':{'dry':dry,'diffcheck':diffcheck,'queuetest':queuetest,'main':main}[sys.argv[1]]()
