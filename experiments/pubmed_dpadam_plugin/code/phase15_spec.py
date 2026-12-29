"""Stdlib-only preregistered phase15 dimensions, rates and selection rules."""
import math

METHODS=('G-Ew','G-F','G-H32','L-F','L-Ew','L-H32')
S1_METHODS=('G-Ew','L-F')
S2_METHODS=('G-H32','L-H32','L-Ew')
SEEDS=(13,42,2026)
UNITS=('A','B')
S1_CANDIDATES=('E0','C0','C1','C2','C3','E1')
S2_CANDIDATES=('V0','V1','V2','V3')
S1_FACTORS={'E0':2.,'C0':1.,'C1':.5,'C2':.25,'C3':1.,'E1':.125,'E2':4.,'E3':.0625}
S2_FACTORS={'V0':.5,'V1':1.,'V2':2.,'V3':4.,'Vlow':.25,'Vhigh':8.}
CENTERS={'G':.0003,'L':.001}
TAIL_BASE={'G-H32':.00158113883,'L-H32':.00158113883,'L-Ew':.0000868531125,'DP-Adam-H32':.00158113883}   # Claude 2026-11-18: same base as the other H32 plugins
SIGMA=5.692702765576543
EPSILON_UPPER=2.989971441128281
PHASE=15
RULE=['final_256_public_select_loss_ascending_unrounded','public_accuracy_descending_unrounded',
      'declared_table_order_then_single_extension']
CELLS={
 'A':dict(model_name='roberta-base',short='RB',h=768,grape_core=2928729,lora_core=294912,
          H32_scale=.020838516634648047,Ew_scale=.0085543491607599897,
          Q='5a58bddca3eb0aab77f7f2781f69e0a29f5d1c22d070a096af9e36730a6bc8e5',
          R='b41fb7a02676ac731de56d1364dd387bb4924083987b22134adc826af125001a'),
 'B':dict(model_name='roberta-large',short='RL',h=1024,grape_core=6669401,lora_core=786432,
          H32_scale=.014947770659489795,Ew_scale=.007049564562047084,
          Q='ba95bc0bc1c62f5d2b788fa43488bfb11857166ee393b88e0cd7e6c60de17ba2',
          R='a554b5873606ffd63dd0f4be05ff0824d77f833f21d281cec484635e1b897e81')}

def parent_method(method):return 'G-Ew' if method.startswith('G-') else 'L-F'
def grouped(method):return method in S2_METHODS
def coordinates(unit,method):
 c=CELLS[unit];core=c['grape_core'] if method.startswith('G-') else c['lora_core']
 tail=50265*c['h'] if method.endswith('Ew') else 32 if method.endswith('H32') else 0
 return core,tail,core+tail
def multiplier(candidate,step):
 if isinstance(step,bool) or not isinstance(step,int) or not 1<=step<=256:raise ValueError('Logical step must be1..256')
 if candidate not in S1_FACTORS:raise ValueError('Undeclared core candidate')
 return (.1 if step==256 else 1.-.9*(step-1)/255) if candidate=='C3' else 1.
def core_rate(row,step):return CENTERS[row['method'][0]]*S1_FACTORS[row['core_candidate']]*multiplier(row['core_candidate'],step)
def tail_rate(row,step):
 if row['method']=='G-Ew':return core_rate(row,step)
 if not grouped(row['method']):return None
 return TAIL_BASE[row['method']]*S2_FACTORS[row['tail_candidate']]*multiplier(row['core_candidate'],step)
def candidate_order(search):return list(S1_CANDIDATES)+['E2','E3'] if search=='S1' else list(S2_CANDIDATES)+['Vlow','Vhigh']
def choose(rows,search):
 if not rows:raise ValueError('No complete public rows')
 order=candidate_order(search)
 if len({r['candidate'] for r in rows})!=len(rows):raise ValueError('Duplicate candidates')
 for r in rows:
  if r.get('stage')!='public' or r.get('steps')!=256 or not math.isfinite(r['loss']) or not 0<=r['accuracy']<=1 or r['candidate'] not in order:raise ValueError('Invalid final public endpoint')
 return min(rows,key=lambda r:(r['loss'],-r['accuracy'],order.index(r['candidate'])))['candidate']
def extension(search,candidate):
 return ({'E0':'E2','E1':'E3'} if search=='S1' else {'V0':'Vlow','V3':'Vhigh'}).get(candidate)

