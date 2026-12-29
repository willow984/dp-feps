"""Standard-library-only fixed phase16 protocol. No schedule or result selection shortcuts."""
import math
from phase15_spec import S1_CANDIDATES,S2_CANDIDATES,S1_FACTORS,S2_FACTORS,TAIL_BASE,extension,candidate_order
RULE='final_task_horizon_public_select_loss_ascending_unrounded_accuracy_descending_table_order'
METHODS=('G-Ew','G-F','G-H32','L-F','L-Ew','L-H32','DP-Adam-H32')   # Claude 2026-11-18: DP-Adam-H32 added
NEW_CLS_METHODS=('G-F','G-H32','L-Ew','L-H32')
S2_METHODS=('G-H32','L-H32','L-Ew','DP-Adam-H32')
SEEDS=(13,42,2026);UNITS=tuple('ABCDEF');CLS_UNITS=tuple('ABCD');PM_UNITS=tuple('EF')
TASKS={
 'SST2':dict(N=1024,q=1/16,divisor=64,C=.5,steps=1000,sigma=3.080323512232441,epsilon_upper=2.766660472433619,public_select_size=256,confirmation_size=872),
 'MNLI':dict(N=1536,q=1/24,divisor=64,C=10.,steps=1000,sigma=2.7898571652093764,epsilon_upper=1.981085005061166,public_select_size=384,confirmation_size=1500),
 'PM':dict(N=1024,q=.25,divisor=256,C=.5,steps=256,sigma=5.692702765576543,epsilon_upper=2.989971441128281,public_select_size=256,confirmation_size=1024)}
CELLS={
 'A':dict(task='SST2',model_name='roberta-base',source_phase=3,G='C2',L='C2',H32_scale=.001952023912005509),
 'B':dict(task='SST2',model_name='roberta-large',source_phase=5,G='C2',L='C2',H32_scale=.002012077161891786),
 'C':dict(task='MNLI',model_name='roberta-base',source_phase=6,G='C0',L='C3',H32_scale=.03276162340898085),
 'D':dict(task='MNLI',model_name='roberta-large',source_phase=9,G='C0',L='C1',H32_scale=.022589000285915217),
 'E':dict(task='PM',model_name='roberta-base',source_phase=15,H32_scale=.020838516634648047),
 'F':dict(task='PM',model_name='roberta-large',source_phase=15,H32_scale=.014947770659489795)}
CENTERS={'G':.0003,'L':.001,'D':.0001}
def grouped(method):return method in S2_METHODS
def parent_method(method):return 'G-Ew' if method.startswith('G-') else 'L-F'
def original_method(method):return {'G-Ew':'DP_GRAPE','L-F':'DP_LORA','DP-Adam':'DP_ADAM'}[method]
def coordinate_shape(model,method):
 large=model=='roberta-large';h=1024 if large else 768
 total=355412057 if large else 124697433
 core=(6669401 if large else 2928729) if method.startswith('G-') else (786432 if large else 294912)
 tail=50265*h if method.endswith('Ew') or method=='DP-Adam' else 32 if method.endswith('H32') else 0
 if method=='DP-Adam':core=total-tail
 if method=='DP-Adam-H32':core=total-50265*h   # DP-Adam core without the word embedding; 32 H32 coefficients
 return core,tail,core+tail
def coordinates(unit,method):return coordinate_shape(CELLS[unit]['model_name'],method)
def multiplier(candidate,step,horizon):
 if horizon not in (256,1000) or isinstance(step,bool) or not isinstance(step,int) or not 1<=step<=horizon or candidate not in S1_FACTORS:raise ValueError('Undeclared global logical learning-rate context')
 return (.1 if step==horizon else 1.-.9*(step-1)/(horizon-1)) if candidate=='C3' else 1.
def core_rate(row,step):return CENTERS[row['method'][0]]*S1_FACTORS[row['core_candidate']]*multiplier(row['core_candidate'],step,row['steps'])
def tail_rate(row,step):
 if row['method'] in ('G-Ew','DP-Adam'):return core_rate(row,step)
 if not grouped(row['method']):return None
 return TAIL_BASE[row['method']]*S2_FACTORS[row['tail_candidate']]*multiplier(row['core_candidate'],step,row['steps'])
def choose(rows,search):
 if not rows or len({r['candidate'] for r in rows})!=len(rows):raise ValueError('Empty/duplicate candidate set')
 order=candidate_order(search)
 for r in rows:
  if r.get('stage')!='public' or r['steps']!=TASKS[CELLS[r['unit']]['task']]['steps'] or not math.isfinite(r['loss']) or not 0<=r['accuracy']<=1 or r['candidate'] not in order:raise ValueError('Invalid final public endpoint')
 return min(rows,key=lambda r:(r['loss'],-r['accuracy'],order.index(r['candidate'])))['candidate']
def validate_context(row):
 expected=TASKS[row['task']]
 if any(row.get(k)!=expected[k] for k in ('N','q','divisor','C','steps','sigma','epsilon_upper')) or row.get('delta')!=1e-5:raise ValueError('Fixed task privacy context changed')
 if row['N']*row['q']!=row['divisor']:raise ValueError('Fixed Nq divisor')
 return row
