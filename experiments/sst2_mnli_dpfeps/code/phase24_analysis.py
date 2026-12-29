"""Predeclared section9 CPU analysis. No dev-based LR choice, no next batch."""
import json,math,time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from settings import ROOT,read_json,dump,sha
from phase20_safety import install

def loadlines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def scores(rows,temperature=1.):
 z=np.asarray([r['label_logits'] for r in rows],dtype=np.float64)/temperature;y=np.array([r['label'] for r in rows]);p=z.argmax(1)
 return dict(accuracy=float((p==y).mean()),raw_ce=float(np.mean([r['loss'] for r in rows])),calibrated_ce=float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y])),temperature=float(temperature),records=len(rows))
def fit_temperature(rows):
 f=lambda t:scores(rows,math.exp(t))['calibrated_ce']
 lo,hi=math.log(.25),math.log(8);opt=minimize_scalar(f,bounds=(lo,hi),method='bounded',options={'xatol':1e-10});assert opt.success
 t=min([lo,hi,0.,float(opt.x)],key=lambda t:(f(t),abs(t)));return math.exp(t)
def choose(candidates):
 best=min(c['select_calibrated_ce'] for c in candidates)
 eligible=[c for c in candidates if c['select_calibrated_ce']-best<.005]
 return sorted(eligible,key=lambda c:(-c['select_accuracy'],c['learning_rate']))[0]
def mean(xs):return float(np.mean(xs))
def bc_verdict(differences):
 if all(abs(v)<=.004+1e-12 for v in differences):return 'BC10等同于调大学习率（本批预定判据）'
 if all(v<=-.008+1e-12 for v in differences):return 'BC10有学习率以外的作用（本批预定判据）'
 return '不确定'

def aggregate(jobs,common_seeds):
 groups={}
 for row in jobs:
  if row['status']!='complete':continue
  if row['arm'] in ('K0','K1') and row['seed'] not in common_seeds:continue
  key=(row['arm'],row['method'],row['learning_rate'])
  groups.setdefault(key,[]).append(row)
 out=[]
 for (arm,method,lr),rows in sorted(groups.items()):
  evaluations={}
  for step,splits in rows[0]['evaluations'].items():
   evaluations[step]={}
   for split in splits:
    evaluations[step][split]={metric:mean([r['evaluations'][step][split][metric] for r in rows]) if rows[0]['evaluations'][step][split][metric] is not None else None for metric in ('accuracy','raw_ce','calibrated_ce','temperature')}
  out.append(dict(arm=arm,method=method,learning_rate=lr,seeds=sorted(r['seed'] for r in rows),evaluations=evaluations,scope='shared complete seeds' if arm in ('K0','K1') else 'completed seeds, descriptive only'))
 return out

def rules(rows):
 core=[r for r in rows if r['status']=='complete' and r['group']=='core' and r['arm'] in ('K0','K1')]
 sets={s:{(r['arm'],r['learning_rate']) for r in core if r['seed']==s} for s in (13,42,2026)}
 needed={('K0',.004),('K0',.002),('K0',.001),('K1',.002),('K1',.001),('K1',.0005)}
 seeds=[s for s,values in sets.items() if values==needed];out=dict(complete_common_seeds=seeds,G1=dict(status='证据不足'),S1=dict(status='证据不足'),S2=dict(status='证据不足'),selection={})
 sanity=[]
 for lr,ref in ((.001,.602),(.002,.628)):
  rr=[r for r in core if r['arm']=='K0' and r['seed']==13 and r['learning_rate']==lr]
  score=rr[0]['evaluations']['1000']['public_select']['accuracy'] if rr else None
  sanity.append(dict(learning_rate=lr,reference_accuracy=ref,observed_accuracy=score,passed=score is not None and abs(score-ref)<=.035+1e-12))
 out['sanity']=sanity
 if len(seeds)>=2:
  selected={}
  for arm in ('K0','K1'):
   candidates=[]
   for lr in sorted({r['learning_rate'] for r in core if r['arm']==arm}):
    rr=[r for r in core if r['seed'] in seeds and r['arm']==arm and r['learning_rate']==lr]
    candidates.append(dict(learning_rate=lr,select_calibrated_ce=mean([r['evaluations']['1000']['public_select']['calibrated_ce'] for r in rr]),select_accuracy=mean([r['evaluations']['1000']['public_select']['accuracy'] for r in rr])))
   selected[arm]=choose(candidates)['learning_rate'];out['selection'][arm]=dict(candidates=candidates,selected_learning_rate=selected[arm],criterion='1000步public_select均值校准CE，0.005容差，accuracy，再小LR')
  for step,key in (('1000','G1'),('300','S2')):
   stats={arm:{split:{metric:mean([r['evaluations'][step][split][metric] for r in core if r['seed'] in seeds and r['arm']==arm and r['learning_rate']==selected[arm]]) for metric in ('accuracy','raw_ce','calibrated_ce')} for split in ('public_select','explore_dev')} for arm in ('K0','K1')}
   delta=stats['K1']['explore_dev']['accuracy']-stats['K0']['explore_dev']['accuracy'];lower=stats['K1']['explore_dev']['calibrated_ce']<stats['K0']['explore_dev']['calibrated_ce']
   out[key]=dict(status='通过' if key=='G1' and delta>=.01-1e-12 and lower else '未通过' if key=='G1' else '仅报告，不选参',mean_stats=stats,accuracy_delta_pp=delta*100,calibrated_ce_lower=lower,learning_rates=selected)
  k0={lr:mean([r['evaluations']['1000']['explore_dev']['accuracy'] for r in core if r['seed'] in seeds and r['arm']=='K0' and r['learning_rate']==lr]) for lr in (.001,.002,.004)}
  best=max(k0.values());out['S1']=dict(status='学习率偏低成立' if max(k0[.002],k0[.004])-k0[.001]>=.01-1e-12 else '未成立',dev_accuracy_by_lr=k0,max_gain_pp=(max(k0[.002],k0[.004])-k0[.001])*100,selected_lr_among_accuracy_max=abs(k0[selected['K0']]-best)<1e-12)
  if not all(r['passed'] for r in sanity):
   for k in ('G1','S1','S2'):out[k]['arithmetic_only_pending_sanity']=out[k]['status'];out[k]['status']='健全性检查未通过，暂不解读'
 return out

def audit_run(folder,row):
 m=read_json(folder/'metrics.json');meta=read_json(folder/'metadata.json');assert m['status']==meta['status']=='complete' and m['steps']==meta['completed_updates']==meta['accountant_events']==row['steps']
 assert read_json(folder/'config.json')==row
 for f,h in m['artifacts'].items():assert sha(folder/f)==h,(folder,f)
 events=loadlines(folder/'events.jsonl');assert len(events)==row['steps']*2
 for i in range(row['steps']):
  a,b=events[2*i:2*i+2];assert a['event']=='protected_update' and b['event']=='accountant_commit' and a['step']==b['step']==i+1
  assert a['optimizer_step']==i+1 and a['gaussian_events']==1 and a['protected_coordinates']==264537+(32 if row['method']=='H32' else 0)
  assert a['noise_core']==row['sigma']*row['C'] and a['divisor']==row['divisor'] and a['learning_rate']==row['learning_rate']
  assert b['q']==row['q'] and b['sigma']==row['sigma'] and b['planned_horizon']==1000
 return m

def main():
 install('phase24_cpu_analysis',gpu=False);start=time.time();plan=read_json(ROOT/'configs/phase24_jobs.json');ledger=read_json(ROOT/'records/queue_state.json');assert ledger['status']=='complete'
 output=ROOT/'reports/results.json';assert not output.exists(),'No overwrite of existing analysis'
 jobs=[];fits={};cache={}
 # Fit ONLY public_select endpoints before interpreting any dev predictions.
 for row in plan['jobs']:
  status=ledger['jobs'][row['run_id']];rid=status.get('successful_run_id',row['run_id']);folder=ROOT/'results/runs'/rid
  result=dict(run_id=row['run_id'],actual_run_id=rid,arm=row['arm'],group='bc10lr' if row['arm']=='BC10LR' else 'core',method=row['method'],seed=row['seed'],learning_rate=row['learning_rate'],status=status['status'],reason=status.get('reason'),evaluations={})
  if status['status']=='complete':
   actual=read_json(folder/'config.json');assert actual==dict(row,run_id=rid);m=audit_run(folder,actual);cache[rid]=(folder,m)
   if row['arm']!='BC10LR':
    for step in (300,1000):
     p=folder/f'evaluation_{step:04d}_public_select.jsonl';rr=loadlines(p);assert len(rr)==384
     fits[f'{rid}/{step}']=dict(temperature=fit_temperature(rr),public_select_sha256=sha(p))
  jobs.append(result)
 fitpath=ROOT/'records/temperature_fits.json';assert not fitpath.exists();dump(fitpath,dict(protocol='T in [0.25,8], no regularizer, public_select only',fits=fits));fitpath.chmod(0o444)
 for result in jobs:
  if result['status']!='complete':continue
  rid=result['actual_run_id'];folder,m=cache[rid];steps=(100,) if result['group']=='bc10lr' else (300,1000)
  for step in steps:
   result['evaluations'][str(step)]={};splits=('explore_dev',) if result['group']=='bc10lr' else ('public_select','explore_dev')
   temp=1. if result['group']=='bc10lr' else fits[f'{rid}/{step}']['temperature']
   for split in splits:
    p=folder/f'evaluation_{step:04d}_{split}.jsonl';rr=loadlines(p);task='SST2' if result['group']=='bc10lr' else 'MNLI';source=read_json(ROOT/(f'data/{task}/roberta-base/public_select.json' if split=='public_select' else f'data/phase20/{task}/explore_dev.json'))
    assert [(r['id'],r['label']) for r in rr]==[(r['id'],r['label']) for r in source]
    v=scores(rr,temp);assert abs(v['raw_ce']-m['evaluations'][str(step)][split]['loss'])<1e-10 and v['accuracy']==m['evaluations'][str(step)][split]['accuracy']
    if result['group']=='bc10lr':v['calibrated_ce']=None;v['temperature']=None
    v.update(path=str(p.relative_to(ROOT)),sha256=sha(p));result['evaluations'][str(step)][split]=v
  result.update(training_seconds=m['training_seconds'],total_seconds=m['total_seconds'],peak_reserved_gib=m['peak_reserved_gib'],config_path=str((folder/'config.json').relative_to(ROOT)),metrics_path=str((folder/'metrics.json').relative_to(ROOT)),events_path=str((folder/'events.jsonl').relative_to(ROOT)))
 decision=rules(jobs);bc=[]
 for method in ('F','H32'):
  new=[r for r in jobs if r['group']=='bc10lr' and r['method']==method and r['status']=='complete']
  if {r['seed'] for r in new}!={13,42}:continue
  values=[]
  for r in new:
   seed=r['seed'];bcid=f'B20_optimizer_v1_SST2_{method}_BC10_S100_R13' if seed==13 else f'B20_bc10_sst2_r42_SST2_{method}_BC10_S100_R42';baseid=f'P20_screen_v1_SST2_{method}_f1_a0.1_R13' if seed==13 else f'B20_replicate_v1_SST2_{method}_S100_R42'
   def oldscore(rid):
    p=ROOT/'records/baselines'/rid;metric=read_json(p/'metrics.json')
    for f,h in metric['artifacts'].items():assert sha(p/f)==h
    rr=loadlines(p/'evaluation_final.jsonl');assert len(rr)==2000
    return sum(x['prediction']==x['label'] for x in rr)/len(rr)
   a,b=oldscore(baseid),oldscore(bcid);n=r['evaluations']['100']['explore_dev']['accuracy']
   # Bias displacement measured against unchanged pretrained bias, compared with old Adam endpoint.
   oldstate=__import__('torch').load(ROOT/'records/baselines'/baseid/'small_parameters.pt',map_location='cpu',weights_only=True)['parameters']
   pretrained=__import__('torch').load(ROOT/'records/pretrained_biases.pt',map_location='cpu',weights_only=True)
   denom=sum(float((oldstate[k].double()-v.double()).square().sum()) for k,v in pretrained.items() if k in oldstate)**.5
   displacement=read_json(ROOT/'results/runs'/r['actual_run_id']/'bias_displacement.json')['l2'];values.append(dict(seed=seed,Adam1=a,BC10=b,Adam277=n,vs_BC10_pp=100*(n-b),vs_Adam1_pp=100*(n-a),bias_displacement_ratio_vs_Adam1=displacement/denom))
  bc.append(dict(method=method,seeds=values,mean_difference_Adam277_minus_BC10=mean([v['vs_BC10_pp']/100 for v in values]),mean_gain_vs_Adam1_pp=mean([v['vs_Adam1_pp'] for v in values])))
 decision['BC10']=dict(status=bc_verdict([r['mean_difference_Adam277_minus_BC10'] for r in bc]) if len(bc)==2 else '证据不足',methods=bc)
 decision['K1u']=dict(status='仅报告；只有G1通过才用于中心化机制解读',interpretation_enabled=decision['G1']['status']=='通过')
 means=aggregate(jobs,decision['complete_common_seeds'])
 dump(output,dict(status='complete',jobs=jobs,config_means=means,decisions=decision,fit_receipt_sha256=sha(fitpath),protocol_sha256=sha(ROOT/'configs/analysis_protocol.json'),cpu_wall_seconds=time.time()-start))
 lines=['# 阶段24结果','','完整种子：'+str(decision['complete_common_seeds']),'','|run_id|步|划分|accuracy %|原始CE|校准CE|T|','|---|---:|---|---:|---:|---:|---:|']
 for r in jobs:
  for step,ev in r['evaluations'].items():
   for split,v in ev.items():lines.append(f'|{r["actual_run_id"]}|{step}|{split}|{100*v["accuracy"]:.3f}|{v["raw_ce"]:.6f}|{v["calibrated_ce"] if v["calibrated_ce"] is not None else "—"}|{v["temperature"] if v["temperature"] is not None else "—"}|')
 lines+=['','## 配置均值','','K0/K1只使用上述共同完整种子；K1u和BC10对照列出实际已完成种子，仅作描述。温度列为各种子分别拟合后T的算术均值，不重新拟合。','','|臂/方法|LR|种子|步|划分|accuracy %|原始CE|校准CE|平均T|','|---|---:|---|---:|---|---:|---:|---:|---:|']
 for r in means:
  for step,ev in r['evaluations'].items():
   for split,v in ev.items():lines.append(f'|{r["arm"]}/{r["method"]}|{r["learning_rate"]}|{r["seeds"]}|{step}|{split}|{100*v["accuracy"]:.3f}|{v["raw_ce"]:.6f}|{v["calibrated_ce"] if v["calibrated_ce"] is not None else "—"}|{v["temperature"] if v["temperature"] is not None else "—"}|')
 lines+=['','## 预定判据与选参过程','','```json',json.dumps(decision,ensure_ascii=False,indent=2),'```','','## 全部作业终态','']+[f'- {r["run_id"]}：{r["status"]} {r.get("reason") or ""}' for r in jobs]
 (ROOT/'reports/results.md').write_text('\n'.join(lines)+'\n')
 index=['# 原始记录索引','','|run_id|终态|config|metrics|逐条评价|events|日志|','|---|---|---|---|---|---|---|']
 for r in jobs:
  rid=r['actual_run_id'];folder=ROOT/'results/runs'/rid
  def link(name):return f'[{name}](../results/runs/{rid}/{name})' if (folder/name).exists() else '—'
  evaluations='<br>'.join(link(p.name) for p in sorted(folder.glob('evaluation_*.jsonl'))) or '—'
  log=f'[日志](../logs/{rid}.log)' if (ROOT/'logs'/f'{rid}.log').exists() else '—'
  index.append(f'|{rid}|{r["status"]}|{link("config.json")}|{link("metrics.json")}|{evaluations}|{link("events.jsonl")}|{log}|')
 index+=['','未启动项见results.json；所有失败/重试原始状态见records/queue_state.json，不把失败计为已完成。']
 (ROOT/'reports/run_index.md').write_text('\n'.join(index)+'\n')
 brief=['# 阶段24：结果摘要','',f'完成 {sum(r["status"]=="complete" for r in jobs)}/{len(jobs)}，公共完整种子 {decision["complete_common_seeds"]}。']
 for name in ('G1','S1','S2','BC10'):
  v=decision[name];brief+=['',name+'：'+v['status']]
  if 'mean_stats' in v:
   for arm in ('K0','K1'):
    x=v['mean_stats'][arm]['explore_dev'];brief.append(f'- {arm} LR={v["learning_rates"][arm]}：dev accuracy {100*x["accuracy"]:.3f}%，校准CE {x["calibrated_ce"]:.6f}。')
   brief.append(f'- K1−K0 accuracy {v["accuracy_delta_pp"]:+.3f}pp。')
  if name=='S1' and 'max_gain_pp' in v:brief.append(f'- K0较大LR相对1e-3最高提升 {v["max_gain_pp"]:+.3f}pp；校准CE所选LR是否accuracy最高：{v["selected_lr_among_accuracy_max"]}。')
  if name=='BC10':
   for x in v['methods']:brief.append(f'- {x["method"]}：Adam×2.77−BC10 {100*x["mean_difference_Adam277_minus_BC10"]:+.3f}pp；相对Adam×1 {x["mean_gain_vs_Adam1_pp"]:+.3f}pp。')
 missing=[r for r in jobs if r['status']!='complete'];brief+=['',f'失败/中断/未启动共{len(missing)}项。']
 if missing:brief+=['']+[f'- `{r["run_id"]}`：{r["status"]}；{r.get("reason") or "见队列记录"}。' for r in missing]
 if not all(x['passed'] for x in decision['sanity']):brief+=['健全性参照缺失或失败：主判据暂不解读，先查实现。']
 brief+=['','仅本批公开数据结论，无自动下一批。种子级数字、校准温度、选择过程及偏置位移比见reports/results.md与results.json。']
 (ROOT/'SUMMARY_FOR_USER.md').write_text('\n'.join(brief)+'\n')
 print('PHASE24_ANALYSIS_COMPLETE',decision['G1']['status'],decision['BC10']['status'],flush=True)
if __name__=='__main__':main()
