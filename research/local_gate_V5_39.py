"""Frozen local exit rules; independent synthetic evaluation. No real ticket changes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,hashlib,math,time,csv
from pathlib import Path
import numpy as np
from scipy.special import expit
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
# Reuse only frozen V5.38 definitions, never its retrospective run/results.
s=(P/'predictive_scores_V5_38.py').read_text()
exec(s[:s.index("with (P/'history_1254.csv')")])
models=['combined_always','global_gate','local25','local50','local100','soft_discount','fixed_local_mix']
primary='fixed_local_mix'
windows=[25,50,100]
local_cut=.5
discount=.96
def weights(logs,e):
 T=len(logs)
 past=np.r_[0,e[:-1]]
 permit=past>=math.log(threshold)
 cs=np.r_[0,np.cumsum(logs)]
 k=np.arange(T)
 hard=np.stack([((cs[k]-cs[np.maximum(k-w,0)])>local_cut).astype(float)*permit for w in windows])
 recent=np.zeros(T)
 for t in range(1,T):recent[t]=discount*recent[t-1]+logs[t-1]
 soft=permit*expit(recent-1)
 return np.vstack([np.ones(T),permit.astype(float),hard,soft,(hard.sum(0)+soft)/4])
def evaluate539(h):
 e=score(h);prev=np.c_[np.zeros(4),e[:,:-1]];l=e[3]-prev[3]
 w=weights(l,e[3])
 gain=np.log1p(w*np.expm1(l)[None,:])
 assert np.all(np.isfinite(gain))
 np.testing.assert_allclose(gain[0],l,atol=1e-12,rtol=0)
 np.testing.assert_allclose(gain[1],np.where(prev[3]>=math.log(threshold),l,0),atol=1e-12,rtol=0)
 ids=rank[np.arange(1,4),np.sort(h[warm:,:6],axis=1)[:,ix]].sum(-1)
 times=sample_grid[sample_grid<len(ids)]
 bs=[]
 for t in times:
  probs,r=pred_at(h,t,prev[:,t],ids)
  np.testing.assert_allclose(np.log(r[:4]),e[:,t]-prev[:,t],rtol=0,atol=2e-8)
  p=p0+w[:,t,None]*(probs[3]-p0)
  np.testing.assert_allclose(p.sum(1),6,atol=1e-8,rtol=0)
  y=np.zeros(N);y[h[warm+t,:6]]=1
  bs.append(((p0-y)**2).mean()-((p-y)**2).mean(1))
 return gain,np.array(bs).T,w,e[3],times
def simulate(rho,intervals,seed):
 g=np.random.default_rng(seed);core=g.choice(N,3,replace=False);order=np.argsort(g.random((warm+H,N)),axis=1);h=order[:,:7].copy()
 for on,off in intervals:
  chosen=np.flatnonzero(g.random(off-on)<rho)+warm+on
  for t in chosen:
   rem=order[t][~np.isin(order[t],core)];h[t,:6]=np.r_[core,rem[:3]];h[t,6]=rem[3]
 return h
def report539(recs,intervals):
 gains=np.array([x[0] for x in recs]);brier=np.array([x[1] for x in recs]);weights_=np.array([x[2] for x in recs]);evid=np.array([x[3] for x in recs]);times=recs[0][4];T=gains.shape[-1]
 active=np.zeros(T,bool)
 for a,b in intervals:active[a:b]=True
 phases={'all':np.ones(T,bool)}
 if intervals:
  phases['active']=active.copy()
  phases['pre_onset']=np.arange(T)<intervals[0][0]
  phases['inactive_after_onset']=(np.arange(T)>=intervals[0][0])&~active
  phases['after_last']=np.arange(T)>=intervals[-1][1]
  if len(intervals)>1:phases['between']= (np.arange(T)>=intervals[0][1])&(np.arange(T)<intervals[1][0]);phases['second_active']=(np.arange(T)>=intervals[1][0])&(np.arange(T)<intervals[1][1])
 out={}
 for ph,mask in phases.items():
  if not mask.any():continue
  sample=mask[times]
  out[ph]={'rounds_per_history':int(mask.sum()),'brier_samples_per_history':int(sample.sum()),'models':{}}
  for j,n in enumerate(models):
   v=gains[:,j,mask].mean(1)
   out[ph]['models'][n]={'log_gain':bounds(v),'paired_vs_global':bounds(v-gains[:,1,mask].mean(1)),'brier_gain':bounds(brier[:,j,sample].mean(1)) if sample.any() else None,'mean_mixture_weight':float(weights_[:,j,mask].mean()),'histories_active':int((weights_[:,j,mask]>0).any(1).sum())}
 crossings=[crossing(v) for v in evid]
 out['combined_e_crossings']={'ever':sum(v is not None for v in crossings),'during':int(sum(v is not None and active[v-1] for v in crossings)),'before_first':sum(v is not None and v<=intervals[0][0] for v in crossings) if intervals else None}
 return out
with (P/'history_1254.csv').open(encoding='utf-8-sig') as f:
 a=np.array(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
assert np.array_equal(a[:,0],np.arange(1,1255));h=a[:,1:]-1
t0=time.monotonic()
real=evaluate539(h)
old=json.loads((P/'result_V5_38.json').read_text())
np.testing.assert_allclose(real[0][0].mean(),old['historical_reused_descriptive']['combined']['log_gain_per_draw'],atol=1e-12,rtol=0)
np.testing.assert_array_equal(real[0][1:],0)
# Suffix mutation: gate weights and scores before changed draw MUST remain identical.
for t in (100,425,525):
 ll=real[0][0].copy();ee=real[3].copy();ll[t:]+=2.;ee[t:]+=10.
 np.testing.assert_array_equal(weights(ll,ee)[:,:t+1],real[2][:,:t+1])
print('real replay, exact ratio, 3 suffix mutation tests passed',flush=True)
scenarios=[('fair',0.,[]),('early_persistent_2pct',.02,[(0,1000)]),('late_persistent_5pct',.05,[(500,1000)]),('transient_5pct',.05,[(400,500)]),('transient_10pct',.1,[(400,500)]),('recurrent_10pct',.1,[(225,325),(700,800)])]
trials=20;result_summary={};all_recs=[]
for i,(name,rho,intervals) in enumerate(scenarios):
 recs=[]
 for j in range(trials):
  rec=evaluate539(simulate(rho,intervals,539500+100*i+j));recs.append(rec);all_recs.append(rec)
 result_summary[name]=report539(recs,intervals)
 print(name,json.dumps({ph:{n:round(v['models'][n]['log_gain']['mean'],7) for n in ['global_gate','local25','local50','local100','soft_discount',primary]} for ph,v in result_summary[name].items() if ph!='combined_e_crossings'}),flush=True)
res={'version':'V5.39','parameters':{'primary':primary,'global_gate_previous_e':threshold,'windows':windows,'recent_log_gain_cutoff':local_cut,'soft_discount':discount,'soft_offset':1,'primary_mix':'equal weights hard25/50/100 and soft; all require prior E>=20'},'input_sha256':{n:sha(n) for n in ['history_1254.csv','result_V5_38.json','predictive_scores_V5_38.py','change_point_evidence_V5_37.py']},'fresh_histories':len(all_recs),'synthetic_draws':len(all_recs)*(warm+H),'log_scored_draws':len(all_recs)*H,'brier_scored_draws':len(all_recs)*len(sample_grid),'seeds':'539500+100*scenario+replicate 0..19','scenario_definitions':{s:{'rho':r,'intervals_zero_based_half_open':a} for s,r,a in scenarios},'summary':result_summary,'historical_reused_descriptive':{n:{'log_gain':float(real[0][j].mean()),'brier_gain':float(real[1][j].mean()),'mean_weight':float(real[2][j].mean())} for j,n in enumerate(models)},'validation':'V5.38 real combined mean exact replay; gates inactive on real history; 3 future suffix mutations, exact underlying ratio at sampled rounds, marginals sum6; proper blended full-set ratio 1+w*(r-1).','limitations':'20 independent artificial histories per condition, triple anchor matches model, sparse Brier 10 rounds; descriptive paired bootstrap unadjusted; local gates are predictive rules, not independent calibrated tests; no real predictive or prize advantage established.','elapsed_seconds':round(time.monotonic()-t0,2)}
(P/'result_V5_39.json').write_text(json.dumps(res,indent=2)+'\n')
np.savez_compressed(P/'local_gate_paths_V5_39.npz',log_gain=np.stack([r[0] for r in all_recs]),brier_gain=np.stack([r[1] for r in all_recs]),mixture_weight=np.stack([r[2] for r in all_recs]),combined_log_e=np.stack([r[3] for r in all_recs]),actual_log_gain=real[0],actual_brier_gain=real[1],actual_weights=real[2],scenarios=np.repeat([x[0] for x in scenarios],trials),seeds=np.array([539500+i*100+j for i in range(len(scenarios)) for j in range(trials)]),models=np.array(models),brier_grid=sample_grid)
print('complete',res['elapsed_seconds'],flush=True)
