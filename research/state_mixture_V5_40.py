"""V5.40 state probability tracking: proper predictive mixtures, synthetic only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,math,itertools,time,csv,hashlib
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
s=(P/'local_gate_V5_39.py').read_text()
exec(s[:s.index("\nwith (P/'history_1254.csv')")])
names40=['global_gate','local_mix_v539','state_short','state_medium','state_long','state_mixture','hybrid_fixed']
primary40='state_mixture'
# Pre-fixed expected off/on lengths, geometric state durations.
haz=np.array([[150.,50.],[300.,200.],[600.,800.]])
p01=1/haz[:,0];p10=1/haz[:,1];initial=p01/(p01+p10)
def latent(l,parameters=None):
 # Each latent alternative reuses proper past-only adaptive base distribution
 # Q_t. State 0 emits uniform, state 1 emits Q_t. All recursions use past data.
 a=p01 if parameters is None else np.array([parameters[0]])
 b=p10 if parameters is None else np.array([parameters[1]])
 p=a/(a+b);T=len(l);q=np.zeros((len(a),T));pred=np.zeros_like(q)
 for t in range(T):
  q[:,t]=p
  r=np.exp(l[t])
  m=1+p*(r-1)
  pred[:,t]=np.log(m)
  post=p*r/m
  p=a+(1-a-b)*post
 assert np.all((q>=0)&(q<=1))
 return q,pred
def w40(l,e):
 before=np.r_[0,e[:-1]]
 allowed=before>=math.log(threshold)
 q,_=latent(l)
 old=weights(l,e)[-1]
 # Equal prior fixed weights among short/medium/long conditional probabilities.
 # No parameter selected with the evaluation data.
 mix=q.mean(0)*allowed
 return np.vstack([allowed.astype(float),old,q*allowed,mix,.5*(mix+old)])
def check_hmm():
 # Direct enumeration of the 2^3 hidden state paths produces the same joint
 # predictive likelihood ratio as the forward filter.
 l=np.log([.6,2.,1.4]);a=.15;b=.25;start=a/(a+b);tot=0.
 for x in itertools.product([0,1],repeat=3):
  v=start if x[0] else 1-start
  for t in range(3):
   v*=np.exp(l[t]) if x[t] else 1.
   if t<2:
    v*=([[1-a,a],[b,1-b]][x[t]][x[t+1]])
  tot+=v
 _,g=latent(l,(a,b))
 np.testing.assert_allclose(np.exp(g.sum()),tot,rtol=1e-13)
check_hmm()
def evaluate540(h):
 e=score(h);past=np.c_[np.zeros(4),e[:,:-1]];l=e[3]-past[3]
 w=w40(l,e[3]);g=np.log1p(w*np.expm1(l)[None,:])
 assert np.all(np.isfinite(g))
 np.testing.assert_allclose(g[0],np.where(past[3]>=math.log(threshold),l,0),rtol=0,atol=1e-12)
 ids=rank[np.arange(1,4),np.sort(h[warm:,:6],axis=1)[:,ix]].sum(-1)
 times=sample_grid[sample_grid<len(ids)];bs=[]
 for t in times:
  p,r=pred_at(h,t,past[:,t],ids);np.testing.assert_allclose(np.log(r[3]),l[t],rtol=0,atol=2e-8)
  prob=p0+w[:,t,None]*(p[3]-p0);np.testing.assert_allclose(prob.sum(1),6,rtol=0,atol=1e-8)
  y=np.zeros(N);y[h[warm+t,:6]]=1
  bs.append(((p0-y)**2).mean()-((prob-y)**2).mean(1))
 return g,np.array(bs).T,w,e[3],times,l
def synth40(rho,intervals,seed,k=3,change_core=False):
 g=np.random.default_rng(seed);core=g.choice(N,k,replace=False)
 order=np.argsort(g.random((warm+H,N)),axis=1);h=order[:,:7].copy()
 for i,(on,off) in enumerate(intervals):
  if i and change_core:core=g.choice(N,k,replace=False)
  selected=np.flatnonzero(g.random(off-on)<rho)+warm+on
  for t in selected:
   rem=order[t][~np.isin(order[t],core)];h[t,:6]=np.r_[core,rem[:6-k]];h[t,6]=rem[6-k]
 return h
def summarize40(recs,intervals):
 g=np.array([r[0] for r in recs]);b=np.array([r[1] for r in recs]);w=np.array([r[2] for r in recs]);e=np.array([r[3] for r in recs]);times=recs[0][4];T=g.shape[-1]
 active=np.zeros(T,bool)
 for a,z in intervals:active[a:z]=True
 phases={'all':np.ones(T,bool)}
 if intervals:
  phases['active']=active;phases['before']=np.arange(T)<intervals[0][0];phases['after_last']=np.arange(T)>=intervals[-1][1];phases['inactive_after_onset']=(np.arange(T)>=intervals[0][0])&~active
  if len(intervals)>1:phases['second_active']=(np.arange(T)>=intervals[1][0])&(np.arange(T)<intervals[1][1])
 out={}
 for ph,mask in phases.items():
  if not mask.any():continue
  sm=mask[times]
  out[ph]={'rounds_per_history':int(mask.sum()),'brier_per_history':int(sm.sum()),'models':{}}
  for j,n in enumerate(names40):
   x=g[:,j,mask].mean(1)
   out[ph]['models'][n]={'log_gain':bounds(x),'paired_vs_global':bounds(x-g[:,0,mask].mean(1)),'paired_vs_v539':bounds(x-g[:,1,mask].mean(1)),'brier_gain':bounds(b[:,j,sm].mean(1)) if sm.any() else None,'mean_weight':float(w[:,j,mask].mean())}
 xs=[crossing(v) for v in e]
 out['crossings']={'ever':int(sum(v is not None for v in xs)),'during':int(sum(v is not None and active[v-1] for v in xs)),'before':int(sum(v is not None and v<=intervals[0][0] for v in xs)) if intervals else None}
 return out
with (P/'history_1254.csv').open(encoding='utf-8-sig') as f:
 a=np.array(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
assert np.array_equal(a[:,0],np.arange(1,1255));h=a[:,1:]-1
t0=time.monotonic();real=evaluate540(h)
np.testing.assert_array_equal(real[0],0)
for t in (100,425,525):
 l=real[5].copy();e=real[3].copy();l[t:]+=3;e[t:]+=12
 np.testing.assert_array_equal(w40(l,e)[:,:t+1],real[2][:,:t+1])
print('HMM exact enumeration, real gate replay, future mutation checks passed',flush=True)
scenarios=[('fair',0.,[],3,False),('persistent_2pct',.02,[(0,1000)],3,False),('late_5pct',.05,[(500,1000)],3,False),('transient_5pct',.05,[(400,500)],3,False),('transient_10pct',.1,[(400,500)],3,False),('recurrent_changed_core',.1,[(225,325),(700,800)],3,True),('off_grid_7pct',.07,[(337,407)],3,False),('mismatch_single_20pct',.2,[(0,1000)],1,False)]
trials=16;summary={};all_recs=[]
for i,(name,rho,intervals,k,change) in enumerate(scenarios):
 recs=[]
 for j in range(trials):
  rec=evaluate540(synth40(rho,intervals,540500+100*i+j,k,change));recs.append(rec);all_recs.append(rec)
 summary[name]=summarize40(recs,intervals)
 print(name,json.dumps({ph:{n:round(v['models'][n]['log_gain']['mean'],7) for n in ['global_gate','local_mix_v539','state_mixture','hybrid_fixed']} for ph,v in summary[name].items() if ph!='crossings'}),flush=True)
res={'version':'V5.40','parameters':{'primary':primary40,'hazards_expected_off_on':haz.tolist(),'gate':'previous combined E>=20; hypothetical latent filter updated all past draws, prediction blends uniform and proper combined model','primary_mix':'unweighted mean of three prior state probabilities (not selected on outcomes)','hybrid':'equal mix V5.39 local gate and state mixture'},'input_sha256':{n:sha(n) for n in ['history_1254.csv','result_V5_39.json','local_gate_V5_39.py','predictive_scores_V5_38.py','change_point_evidence_V5_37.py']},'fresh_histories':len(all_recs),'synthetic_draws':len(all_recs)*(warm+H),'log_scored_draws':len(all_recs)*H,'brier_scored_draws':len(all_recs)*len(sample_grid),'seeds':'540500+100*scenario+replicate 0..15','scenario_definitions':{n:{'rho':r,'intervals_zero_based_half_open':a,'motif_size':k,'change_core':c} for n,r,a,k,c in scenarios},'summary':summary,'historical_reused_descriptive':{n:{'log_gain':float(real[0][j].mean()),'brier_gain':float(real[1][j].mean()),'mean_weight':float(real[2][j].mean())} for j,n in enumerate(names40)},'validation':'3-step hidden-state 2^3 enumeration matched forward likelihood; historical all gates zero; 3 future mutations; exact full-set probability ratios sampled, marginals sum6.','limitations':'16 independent artificial histories per scenario; sparse marginal Brier grid (10), descriptive paired bootstrap unadjusted; latent active probability is model-specific, not factual real bias; no real prize probability improvement established.','elapsed_seconds':round(time.monotonic()-t0,2)}
# Write arrays before JSON and use explicit native scalars in counts.
np.savez_compressed(P/'state_mixture_paths_V5_40.npz',log_gain=np.stack([r[0] for r in all_recs]),brier_gain=np.stack([r[1] for r in all_recs]),weights=np.stack([r[2] for r in all_recs]),combined_log_e=np.stack([r[3] for r in all_recs]),base_log_ratio=np.stack([r[5] for r in all_recs]),actual_log_gain=real[0],actual_brier_gain=real[1],actual_weights=real[2],scenarios=np.repeat([x[0] for x in scenarios],trials),seeds=np.array([540500+100*i+j for i in range(len(scenarios)) for j in range(trials)]),models=np.array(names40),brier_grid=sample_grid)
(P/'result_V5_40.json').write_text(json.dumps(res,indent=2)+'\n')
print('complete',res['elapsed_seconds'],flush=True)
