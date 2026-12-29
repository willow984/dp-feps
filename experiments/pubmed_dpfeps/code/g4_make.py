"""G4 configs (design: H32_1022/notes/G4_DP-BiTFiT基线与PubMed隐私预算扫描_20261104.md; approval records/authorization_20261104_G4.json).

G4AS  DP-BiTFiT public selection: 6 cells x 6 LR candidates x seed 13, public_train -> public_select (goal_train.py).
      DP-BiTFiT = goal_engine core_extra='bitfit' with frozen vocabulary (G0-5): all biases, no rank-1 coordinates.
      Every other field = the F row of the same cell (base: r1_rows F row; large: g0_rows.large_row with F overrides,
      exactly as checks/G0_bitfit.json), so DP parameters, data, steps and evaluation equal the full scheme's.
G4AF  DP-BiTFiT formal (stage 2, built only from the selection locks): chosen candidate x seeds 7/13/42/1234/2026.
G4BH  PubMed-base lr1 + H32 = the G3-H row with sigma / epsilon / receipt replaced (epsilon 1 and 8).
G4BF  PubMed-base lr1 + F (same core, frozen vocabulary) at epsilon 1, 3 and 8.
G4BL  PubMed-base DP-GRAPE / DP-LoRA / DP-Adam: the G3-B legacy row (original R13 config, seed and run_id changed) with
      sigma, epsilon_upper and the receipt (g3_legacy/<P>/checks/G4_accounting_*.json) replaced; g3_legacy_run.py checks it.
Every queued job carries est_mem_gb = ceil(1.1 x dry-run nvidia-smi peak + 0.3) (G4 dry runs, or the G3 dry runs for
rows whose memory does not depend on sigma).
Usage: g4_make.py dry | stage1 | queuetest | stage2"""
import json,math,sys
from settings import ROOT,read_json,sha
from lr_contract import schedule
from r1_rows import row as r1_row
from g0_rows import large_row
import g3_make as G3
AUTH='records/authorization_20261104_G4.json'
S5=(7,13,42,1234,2026)
CELLS=('PM_RB','SST2_RB','MNLI_RB','PM_RL','SST2_RL','MNLI_RL')
CANDS={'Em':(2.5e-4,False),'C2':(5e-4,False),'C1':(1e-3,False),'C3':(2e-3,True),'C0':(2e-3,False),'Ep':(4e-3,False)}
ORDER=('Em','C2','C1','C3','C0','Ep')  # ascending mean learning rate (C3: 2e-3 -> 2e-4 linear, mean ~1.1e-3); tie order
COORD={'RB':153945,'RL':323673}
RECEIPT={'1':'records/accounting_PM256_eps1_G0.json','3':'records/source_accounting_PM.json','8':'records/accounting_PM256_eps8_G0.json'}
EPS_UPPER={'1':1.0,'3':2.989971441128281,'8':8.0}
LEG={'DP-GRAPE':('P15','P15_A_PM_RB_G_Ew_formal_C1_NA'),'DP-LoRA':('P15','P15_A_PM_RB_L_F_formal_C3_NA'),'DP-Adam':('P16','P16_E_PM_RB_DP_Adam_formal_C3_NA')}

def bitfit_row(cell,cand,seed,rid,stage='goal_G4',purpose='matrix',steps=None):
 task,size=cell.split('_')
 if size=='RB':r=r1_row(task,'F','none',1.,seed,rid,stage=stage,purpose=purpose)
 else:
  r=large_row(task,'none',1.,seed,rid,stage=stage,purpose=purpose);r.update(method='F',variant='F',tail_learning_rate=None,tail_scale=None,schedule=None)
 assert r['method']=='F' and r.get('bias_lr_multiplier',1.) in (1,1.,None)
 lr,decay=CANDS[cand];T=r['steps'];assert T==(256 if task=='PM' else 1000) and r.get('planned_horizon',T)==T
 r.update(core_extra='bitfit',learning_rate=lr,schedule=schedule('C3',T) if decay else None,planned_horizon=T,candidate=cand,core_candidate=cand,
  logical_arm='BiTFiT',actual_variant=f'BiTFiT_{cand}',phase='goal_claude_G4',unit='G4A',cell=cell,arm='DP-BiTFiT',
  evaluation_splits=['public_select'],evaluation_steps=[128,256] if task=='PM' else [300,1000],selection_ref=None,selection_sha256=None,
  expected_dp_coordinates=COORD[size],bias_lr_multiplier=1.)
 r.pop('p_lr_multiplier',None);r.pop('p_normalize',None)
 if steps:r.update(steps=steps,evaluation_steps=[steps])
 return r

def formal(r,unit):
 task=r['task']
 r.update(stage='formal',purpose='formal',public_data_only=False,train_split='private_train',evaluation_split='confirmation',evaluation_splits=['confirmation'],
  evaluation_steps=[r['steps']],auxiliary_split='confirmation_mismatched' if task=='MNLI' else None,authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),
  scope='goal_claude_gpu0123_formal_G4',phase='goal_claude_G4',unit=unit)
 return r

def selection_lock(cell):
 p=f'records/selection_lock_G4A_{cell}.json';l=read_json(ROOT/p);assert l['cell']==cell and l['chosen'] in CANDS;return p,l['chosen']

def af_row(cell,seed,steps=None,cand=None):
 """Stage 2. cand is only given for dry tests (no lock yet); real rows always take the lock."""
 if cand is None:path,cand=selection_lock(cell);ref,h=path,sha(ROOT/path)
 else:ref,h='dry test (no lock)',None
 rid=f'G4AF_{cell}_bitfit_{cand}_R{seed}';r=formal(bitfit_row(cell,cand,seed,rid,stage='formal',purpose='formal'),'G4AF')
 r.update(selection_ref=ref,selection_sha256=h)
 if steps:r.update(steps=steps,evaluation_steps=[steps])
 return r

def eps_fields(e):
 p=RECEIPT[e];a=read_json(ROOT/p);assert a['status']=='passed' and a['epsilon_upper']<=EPS_UPPER[e]
 return dict(sigma=a['sigma'],epsilon_upper=EPS_UPPER[e],accounting_receipt_path=p,accounting_receipt_sha256=sha(ROOT/p),epsilon_target=e)

def bh_row(e,seed,steps=None):
 r=G3.h_row('PM','RB',seed);base_sigma=r['sigma'];assert base_sigma==read_json(ROOT/RECEIPT['3'])['sigma']
 r.update(run_id=f'G4BH_PM_RB_e{e}_lr1_p1_V2_R{seed}',authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),scope='goal_claude_gpu0123_formal_G4',
  phase='goal_claude_G4',unit='G4BH',cell='PM_RB',arm='lr1+H32',**eps_fields(e))
 if steps:r.update(steps=steps,evaluation_steps=[steps])
 return r

def bf_row(e,seed,steps=None):
 rid=f'G4BF_PM_RB_e{e}_lr1F_p1_R{seed}';r=r1_row('PM','F','lr1',1.,seed,rid,stage='formal',purpose='formal')
 r=formal(r,'G4BF');r.update(cell='PM_RB',arm='lr1+F',p_lr_multiplier=1.,logical_arm='F_lr1_p1',actual_variant='F_lr1_p1',
  selection_ref='same configuration as G3-H PubMed-base (r1_rows: P x1, core LR 5e-4), vocabulary frozen',selection_sha256=None,**eps_fields(e))
 if steps:r.update(steps=steps,evaluation_steps=[steps])
 return r

def bl_row(arm,e,seed):
 P,pre=LEG[arm];c=G3.b_row(P,pre,arm,seed);rec=read_json(ROOT/'records/G4_legacy_receipts.json')['receipts'][f'{P}_eps{e}']
 assert sha(ROOT/rec['path'])==rec['sha256'] and rec['epsilon_upper']<=EPS_UPPER[e]
 rid=f'G4BL_e{e}_{pre}_R{seed}'
 row=dict(c['row'],run_id=rid,sigma=rec['sigma'],epsilon_upper=EPS_UPPER[e],accounting_receipt_path=rec['copy_relative'],accounting_receipt_sha256=rec['sha256'])
 c.update(run_id=rid,row=row,changed_keys=['seed','run_id','sigma','epsilon_upper','accounting_receipt_path','accounting_receipt_sha256'],
  authorization=AUTH,authorization_sha256=sha(ROOT/AUTH),cell='PM_RB',arm=arm,epsilon_target=e,unit='G4BL')
 return c

# ---- memory estimates (queue gate)
def est(peak_mib):return math.ceil(1.1*peak_mib/1024+0.3)
def mem_table():
 g4=read_json(ROOT/'records/G4_dry_memory.json')['runs'];g3=read_json(ROOT/'records/G3_dry_memory.json')['runs'];t={}
 for r in g4.values():
  assert r['exit']==0 and r['peak_nvsmi_mib']>0;k=r['key'];t[k]=max(t.get(k,0),est(r['peak_nvsmi_mib']))
 for r in g3.values():
  if r['cell']=='PM_RB':t.setdefault(r['arm'],est(r['peak_nvsmi_mib']))  # lr1+H32, DP-Adam, DP-GRAPE, DP-LoRA (memory does not depend on sigma)
 return t
def key(c):return f"bitfit|{c['cell']}" if c['arm']=='DP-BiTFiT' else c['arm']

def write(name,rows):
 out=ROOT/f'configs/{name}';out.mkdir(parents=True,exist_ok=False)
 for r in rows:(out/f"{r['run_id']}.json").write_text(json.dumps(r,indent=1)+'\n')
 (ROOT/f'configs/{name}_jobs.json').open('x').write(json.dumps([r['run_id'] for r in rows],indent=1)+'\n')
 print(name,len(rows),'configs')

def dry():
 """Configs for code/g4_dry.py (public data only): BiTFiT selection rows (C3 in all 6 cells, plus Ep in SST2_RB),
 BiTFiT formal dry (PM_RB, MNLI_RL), G4BF eps1, G4BH eps8, G4BL DP-GRAPE eps1 / DP-LoRA eps8 / DP-Adam eps1."""
 rows=[bitfit_row(c,'C3',7,f'G4T_{c}_bitfit_C3',purpose='test',steps=5) for c in CELLS]+[bitfit_row('SST2_RB','Ep',7,'G4T_SST2_RB_bitfit_Ep',purpose='test',steps=5)]
 rows+=[af_row('PM_RB',7,steps=5,cand='C2'),af_row('MNLI_RL',7,steps=5,cand='C1'),bf_row('1',7,steps=5),bh_row('8',7,steps=5)]
 rows+=[bl_row('DP-GRAPE','1',7),bl_row('DP-LoRA','8',7),bl_row('DP-Adam','1',7)]
 for r in rows:r['dry_key']=key(r)
 write('g4dry',rows)

def stage1():
 A=[bitfit_row(c,k,13,f'G4AS_{c}_bitfit_{k}_R13') for c in CELLS for k in ORDER]
 BH=[bh_row(e,s) for e in ('1','8') for s in S5];BF=[bf_row(e,s) for e in ('1','3','8') for s in S5]
 BL={a:[bl_row(a,e,s) for e in ('1','8') for s in S5] for a in LEG}
 assert len(A)==36 and len(BH)==10 and len(BF)==15 and all(len(v)==10 for v in BL.values())
 t=mem_table()
 for r in A+BH+BF+sum(BL.values(),[]):r['est_mem_gb']=t[key(r)]
 large=[r for r in A if r['cell'].endswith('RL') and not r['cell'].startswith('PM')]+[r for r in A if r['cell']=='PM_RL']
 basecls=[r for r in A if r['cell'] in ('SST2_RB','MNLI_RB')];basepm=[r for r in A if r['cell']=='PM_RB']
 heavy=[x for pair in zip(BL['DP-GRAPE'],BL['DP-Adam']) for x in pair]
 order=large+basecls+heavy+basepm+BL['DP-LoRA']+[x for pair in zip(BH,BF[:5]+BF[10:]) for x in pair]+BF[5:10]
 assert len(order)==91 and len({r['run_id'] for r in order})==91
 write('g4s1',order)

def queuetest():
 """Three rows through the queue (run it with GOAL_FORMAL_DRY=1 G3_LEGACY_DRY=1): one selection row (3 steps, test),
 one G4BF formal row (dry, 3 steps), one G4BL legacy row (dry benchmark)."""
 rows=[bitfit_row('MNLI_RB','C1',7,'G4Q_MNLI_RB_bitfit_C1',purpose='test',steps=3),bf_row('8',7,steps=3),bl_row('DP-LoRA','1',7)]
 rows[1]['run_id']='G4BF_QTEST_e8';rows[2]['run_id']=rows[2]['row']['run_id']='G4BL_QTEST_e1_LoRA'
 t=mem_table()
 for r in rows:r['est_mem_gb']=t[key(r)]
 write('g4q',rows)

def stage2():
 rows=[af_row(c,s) for c in CELLS for s in S5];t=mem_table()
 for r in rows:r['est_mem_gb']=t[key(r)]
 rows.sort(key=lambda r:(0 if r['cell'].endswith('RL') else 1,0 if not r['cell'].startswith('PM') else 1))
 write('g4s2',rows)
if __name__=='__main__':{'dry':dry,'stage1':stage1,'queuetest':queuetest,'stage2':stage2}[sys.argv[1]]()
