"""G4D configs (design: H32_1022/notes/G4D_表4-large补全_PubMed隐私预算扫描_20261107.md; approval
records/authorization_20261107_G4D.json). PubMed RoBERTa-large only; 65 formal jobs; seeds 7/13/42/1234/2026.
G4DH  lr1 + H32 (full scheme): g3_make.h_row('PM','RL',seed) (p4_V1) with sigma / epsilon_upper / receipt replaced; eps 1, 8.
G4DF  lr1 + F (same learnable core, frozen vocabulary): g0_rows.large_row('PM','lr1',4.,...) with the vocabulary frozen the way
      g4_make.bitfit_row does for large (method/variant F, no tail LR / scale) + formal fields; eps 1, orig, 8.
G4DL  original phase code (g3_legacy_run.py): g3_make.b_row (original formal R13 config) with seed, run_id, sigma, epsilon_upper,
      receipt (+ epsilon_target for phase 2) replaced; DP-Adam (P16), DP-GRAPE / DP-LoRA (P15), fixed-core H32 (P2) x eps 1, 8.
No sigma is computed here: GOAL engine rows use records/accounting_PM256_eps{1,8}_G0.json (orig: records/source_accounting_PM.json);
phases 15/16 the G4-B receipts (records/G4_legacy_receipts.json); phase 2 records/G4D_legacy_receipts.json (code/g4d_prepare.py).
Difference checks are enforced here (assertions) and printed by 'diffcheck'.
est_mem_gb = ceil(1.1 x dry-run nvidia-smi peak + 0.3): G3 dry runs for lr1+H32 / DP-Adam / DP-GRAPE / DP-LoRA (PM_RL; memory does
not depend on sigma), the G4D dry runs for lr1+F and the phase-2 fixed core.
Usage: g4d_make.py dry | diffcheck | queuetest | main"""
import json,math,sys
from settings import ROOT,read_json,sha
from g0_rows import large_row
import g3_make as G3
from g4c_make import CORE_KEYS,H_ALLOWED,F_ALLOWED,diff
AUTH='records/authorization_20261107_G4D.json'
S5=(7,13,42,1234,2026)
RECEIPT={'1':'records/accounting_PM256_eps1_G0.json','8':'records/accounting_PM256_eps8_G0.json','orig':'records/source_accounting_PM.json'}
EPS_UPPER={'1':1.0,'8':8.0}
LEG=[('P16','P16_F_PM_RL_DP_Adam_formal_C1_NA','DP-Adam'),('P15','P15_B_PM_RL_G_Ew_formal_C2_NA','DP-GRAPE'),
     ('P15','P15_B_PM_RL_L_F_formal_C1_NA','DP-LoRA'),('P2','PM_RL_H32_formal_C2','H32_fixed')]
CTX=dict(N=1024,q=.25,divisor=256,C=.5,delta=1e-5,steps=256)
def eps_fields(e):
 p=RECEIPT[e];a=read_json(ROOT/p);assert a['status']=='passed' and a['task']=='PM'
 assert all(a[k]==v for k,v in CTX.items() if k!='steps') and a['logical_updates']==256
 if e=='orig':return dict(accounting_receipt_path=p,accounting_receipt_sha256=sha(ROOT/p),epsilon_target='orig'),a
 assert a['epsilon_upper']<=EPS_UPPER[e]
 return dict(sigma=a['sigma'],epsilon_upper=EPS_UPPER[e],accounting_receipt_path=p,accounting_receipt_sha256=sha(ROOT/p),epsilon_target=float(e)),a
def tag(r):r.update(authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),scope='goal_claude_gpu012_formal_G4D',phase='goal_claude_G4D');return r
def short(r,steps):
 if steps:r.update(steps=steps,evaluation_steps=[steps])
 return r
def dh_row(e,seed,steps=None):
 base=G3.h_row('PM','RL',seed);assert base['candidate']=='V1' and base['p_lr_multiplier']==4.
 f,_=eps_fields(e);r=tag(dict(base,run_id=f'G4DH_PM_RL_e{e}_lr1_p4_V1_R{seed}',unit='G4DH',**f))
 d=set(diff(base,r));assert d<=H_ALLOWED,d-H_ALLOWED
 assert all(r[k]==v for k,v in CTX.items())
 return short(r,steps)
def formal(r,unit):
 r.update(stage='formal',purpose='formal',public_data_only=False,train_split='private_train',evaluation_split='confirmation',evaluation_splits=['confirmation'],
  evaluation_steps=[r['steps']],auxiliary_split=None,unit=unit)
 return tag(r)
def df_row(e,seed,steps=None):
 rid=f'G4DF_PM_RL_e{e}_lr1F_p4_R{seed}'
 r=large_row('PM','lr1',4.,seed,rid,stage='formal',purpose='formal')
 r.update(method='F',variant='F',tail_learning_rate=None,tail_scale=None)  # frozen vocabulary, as g4_make.bitfit_row (large)
 r=formal(r,'G4DF');f,a=eps_fields(e)
 r.update(cell='PM_RL',arm='lr1+F',p_lr_multiplier=4.,logical_arm='F_lr1_p4',actual_variant='F_lr1_p4',
  selection_ref='same core as the G3-H PubMed-large full-scheme row (G2 lock p4_V1: P x4, core LR of the phase-22 large template), vocabulary frozen',
  selection_sha256=None,**f)
 # must equal the full-scheme row of the same budget / seed in every core and privacy field
 ref=dh_row(e,seed) if e!='orig' else tag(dict(G3.h_row('PM','RL',seed),**eps_fields('orig')[0]))
 if e=='orig':assert r['sigma']==a['sigma']==ref['sigma']
 for k in CORE_KEYS:assert r.get(k,'<missing>')==ref.get(k,'<missing>'),(k,r.get(k),ref.get(k))
 d=set(diff(ref,r))-F_ALLOWED-{'cell'};assert not d,d
 return short(r,steps)
def receipt(P,e):
 if P=='P2':rec=read_json(ROOT/'records/G4D_legacy_receipts.json')['receipts'][f'P2_eps{e}']
 else:rec=read_json(ROOT/'records/G4_legacy_receipts.json')['receipts'][f'{P}_eps{e}']
 assert sha(ROOT/rec['path'])==rec['sha256'] and rec['epsilon_upper']<=EPS_UPPER[e];return rec
def dl_row(P,prefix,arm,e,seed):
 c=G3.b_row(P,prefix,arm,seed);assert c['cell']=='PM_RL';rec=receipt(P,e)
 rid=f'G4DL_e{e}_{prefix}_R{seed}';orig=c['row'];assert all(orig[k]==v for k,v in CTX.items()) and orig['model_name']=='roberta-large'
 row=dict(orig,run_id=rid,sigma=rec['sigma'],epsilon_upper=EPS_UPPER[e],accounting_receipt_path=rec['copy_relative'],accounting_receipt_sha256=rec['sha256'])
 ck=['seed','run_id','sigma','epsilon_upper','accounting_receipt_path','accounting_receipt_sha256']
 if 'epsilon_target' in orig:row['epsilon_target']=float(e);ck.append('epsilon_target')
 c.update(run_id=rid,row=row,changed_keys=ck,authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),arm=arm,epsilon_target=float(e),unit='G4DL')
 return c
def wrapper():
 import importlib.util
 spec=importlib.util.spec_from_file_location('w',ROOT/'code/g3_legacy_run.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w);return w
def check_legacy(rows):
 w=wrapper();out=[w.check_changes(c,c['row'],w.GOAL/'g3_legacy'/c['phase']) for c in rows]
 assert all(b and b['sigma']==c['row']['sigma'] for b,c in zip(out,rows));return out
def all_rows():
 H=[dh_row(e,s) for e in ('1','8') for s in S5]
 F=[df_row(e,s) for e in ('1','orig','8') for s in S5]
 L=[dl_row(P,pre,a,e,s) for P,pre,a in LEG for e in ('1','8') for s in S5]
 assert len(H)==10 and len(F)==15 and len(L)==40 and len({r['run_id'] for r in H+F+L})==65
 check_legacy(L);return H,F,L
# ---- memory estimates for the queue gate
def est(peak_mib):return math.ceil(1.1*peak_mib/1024+0.3)
def mem_key(c):return f"{c['cell']}|{c['arm']}"
def mem_table():
 t={}
 for r in read_json(ROOT/'records/G3_dry_memory.json')['runs'].values():
  if r['cell']=='PM_RL':assert r['exit']==0;t[f"PM_RL|{r['arm']}"]=est(r['peak_nvsmi_mib'])
 for r in read_json(ROOT/'records/G4D_dry_memory.json')['runs'].values():
  assert r['exit']==0 and r['peak_nvsmi_mib']>0;k=r['key'];t[k]=max(t.get(k,0),est(r['peak_nvsmi_mib']))
 return t
def write(name,rows):
 out=ROOT/f'configs/{name}';out.mkdir(parents=True,exist_ok=False)
 for r in rows:(out/f"{r['run_id']}.json").write_text(json.dumps(r,indent=1)+'\n')
 (ROOT/f'configs/{name}_jobs.json').open('x').write(json.dumps([r['run_id'] for r in rows],indent=1)+'\n');print(name,len(rows),'configs')
def dry():
 """8 dry configs (public data): G4DH eps1; G4DF orig / eps8; G4DL P16 DP-Adam eps1, P15 DP-GRAPE eps8, P15 DP-LoRA eps1, P2 H32 eps1 and eps8."""
 rows=[dh_row('1',7,steps=5),df_row('orig',7,steps=5),df_row('8',7,steps=5)]
 rows+=[dl_row(*LEG[0],'1',7),dl_row(*LEG[1],'8',7),dl_row(*LEG[2],'1',7),dl_row(*LEG[3],'1',7),dl_row(*LEG[3],'8',7)]
 check_legacy(rows[3:])
 for r in rows:r['dry_key']=mem_key(r)
 write('g4d_dry',rows)
def diffcheck():
 H,F,L=all_rows();h=H[0];base=G3.h_row('PM','RL',h['seed'])
 print('G4DH vs G3 h_row:',diff(base,h))
 f=F[0];print('G4DF vs G4DH (same eps/seed):',diff(dh_row('1',f['seed']),f))
 f=F[5];print('G4DF orig vs h_row + orig receipt:',diff(tag(dict(G3.h_row('PM','RL',f['seed']),**eps_fields('orig')[0])),f))
 out=check_legacy(L);print('G4DL check_changes: all',len(L),'pass; e.g.',out[0],'| P2:',out[-1])
 sig={}
 for r in H+F+L:sig.setdefault(str(r['epsilon_target']),set()).add(r.get('row',r)['sigma'])
 print('sigma by epsilon_target:',{k:sorted(v) for k,v in sig.items()})
def queuetest():
 """Three rows through the queue (run with GOAL_FORMAL_DRY=1 G3_LEGACY_DRY=1): G4DH, G4DF (3 steps, dry) and the phase-2 G4DL row (dry)."""
 rows=[dh_row('8',7,steps=3),df_row('1',7,steps=3),dl_row(*LEG[3],'8',7)]
 rows[0]['run_id']='G4DH_QTEST';rows[1]['run_id']='G4DF_QTEST';rows[2]['run_id']=rows[2]['row']['run_id']='G4DL_QTEST_e8_PM_RL_H32'
 t=mem_table()
 for r in rows:r['est_mem_gb']=t[mem_key(r)]
 write('g4d_qtest',rows)
def main():
 H,F,L=all_rows();t=mem_table()
 for r in H+F+L:r['est_mem_gb']=t[mem_key(r)]
 # longest first (DP-Adam ~4 h), then DP-GRAPE, fixed core, full scheme, frozen vocabulary, DP-LoRA; eps alternating within a row
 rank={'DP-Adam':0,'DP-GRAPE':1,'H32_fixed':2,'lr1+H32':3,'lr1+F':4,'DP-LoRA':5}
 def key(r):e=str(r['epsilon_target']).replace('.0','');return (rank[r['arm']],S5.index(r.get('row',r)['seed']),{'1':0,'8':1,'orig':2}[e])
 order=sorted(H+F+L,key=key);assert len(order)==65
 write('g4d_main',order)
if __name__=='__main__':{'dry':dry,'diffcheck':diffcheck,'queuetest':queuetest,'main':main}[sys.argv[1]]()
