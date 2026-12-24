"""Prospective within each artificial history: proper log and marginal Brier scores.
V5.37 detector parameters frozen. No tickets, no actual bias claim."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys, csv, json, math, time, hashlib, itertools
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
source=(P/'change_point_evidence_V5_37.py').read_text()
# Load only the frozen definitions, excluding all historical/synthetic execution.
exec(source[source.index('N=45;'):source.index('# Small universe')])
exec(source[source.index('def synth('):source.index('def wilson(')])
names=['fixed','restart','finite','combined','gate_combined']
motifs=np.zeros((K,3),int)
m=np.array(list(itertools.combinations(range(N),3)))
motifs[rank[np.arange(1,4),m].sum(-1)]=m
sample_grid=np.array([0,100,250,399,425,475,525,650,800,999])
p0=6/45; pforced=3/42
rng=np.random.default_rng(538999)
def bounds(x):
 x=np.asarray(x)
 if len(x)==0:return None
 b=x[rng.integers(len(x),size=(2000,len(x)))].mean(1)
 return {'mean':float(x.mean()),'bootstrap95':np.quantile(b,[.025,.975]).tolist(),'n_histories':len(x)}
def pred_at(h,t,previous,ids):
 # Previous evidence and observed prefix only. For past/expired components
 # predictive distribution is uniform, so only active alternatives contribute.
 raw=np.zeros((3,K))
 for j,s in enumerate(starts[:np.searchsorted(starts,t,side='right')]):
  c=np.bincount(ids[s:t].ravel(),minlength=K)
  v=np.exp(logmass-math.log(K)+(t-s)*miss[None,:]+c[:,None]*diff[None,:])@strength
  if j==0:raw[0]=v
  raw[1]+=v/len(starts)
  raw[2]+=v*np.sum(t-s<durations)/(len(starts)*len(durations))
 raw=np.concatenate([raw,raw.mean(0,keepdims=True)])
 w=raw/np.exp(previous[:4,None])
 total=w.sum(1)
 marginal=np.zeros((4,N))
 for j in range(4):
  present=sum(np.bincount(motifs[:,k],weights=w[j],minlength=N) for k in range(3))
  marginal[j]=p0+(pforced-p0)*total[j]+(1-pforced)*present
 assert np.all((marginal>=0)&(marginal<=1))
 np.testing.assert_allclose(marginal.sum(1),6,rtol=0,atol=1e-8)
 ratio=1-total+K/math.comb(6,3)*w[:,ids[t]].sum(1)
 # Gate fixed in advance: always forecast with uniform until PRIOR E>=20.
 gate=previous[3]>=math.log(threshold)
 marginal=np.vstack([marginal,marginal[3] if gate else np.full(N,p0)])
 ratio=np.r_[ratio,ratio[3] if gate else 1.]
 return marginal,ratio
def evaluate(h):
 e=score(h)
 prev=np.c_[np.zeros(4),e[:,:-1]]
 logs=e-prev
 gate=prev[3]>=math.log(threshold)
 logs=np.vstack([logs,np.where(gate,logs[3],0.)])
 ids=rank[np.arange(1,4),np.sort(h[warm:,:6],axis=1)[:,ix]].sum(-1)
 times=sample_grid[sample_grid<len(ids)]
 bs=[]
 for t in times:
  p,r=pred_at(h,t,prev[:,t],ids)
  np.testing.assert_allclose(np.log(r),logs[:,t],rtol=0,atol=2e-8)
  y=np.zeros(N);y[h[warm+t,:6]]=1
  bs.append(((p0-y)**2).mean()-((p-y)**2).mean(1))
 return logs,np.array(bs).T,gate,e,times
def report(histories,on,off,rho):
 logs=np.array([r[0] for r in histories]);bs=np.array([r[1] for r in histories]);gates=np.array([r[2] for r in histories]);ev=np.array([r[3] for r in histories])
 times=histories[0][4]
 sections={'all':(0,len(logs[0,0]))}
 if rho:sections.update({'before':(0,on),'active':(on,off),'after':(off,len(logs[0,0]))})
 out={}
 for phase,(a,b) in sections.items():
  if a==b:continue
  ix=(times>=a)&(times<b)
  out[phase]={n:{'log_gain_per_draw':bounds(logs[:,j,a:b].mean(-1)),'brier_gain_sampled':bounds(bs[:,j,ix].mean(-1)) if ix.any() else None} for j,n in enumerate(names)}
  out[phase]['gate_active_draws']=int(gates[:,a:b].sum())
  out[phase]['gate_active_histories']=int(gates[:,a:b].any(1).sum())
  out[phase]['brier_sample_rounds_per_history']=int(ix.sum())
 crossings=[crossing(y) for y in ev[:,3]]
 out['combined_detections']={'ever':sum(x is not None for x in crossings),'pre_onset':sum(x is not None and x<=on for x in crossings) if rho else None,'during':sum(x is not None and on<x<=off for x in crossings) if rho else None}
 return out
with (P/'history_1254.csv').open(encoding='utf-8-sig') as f:
 a=np.array(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
assert np.array_equal(a[:,0],np.arange(1,1255))
real=a[:,1:]-1
t0=time.monotonic()
actual=evaluate(real)
# Independent mutation of future observations, with previous forecast unchanged.
for t in [100,425,525]:
 alt=real.copy();alt[warm+t:]=(alt[warm+t:]+11)%45
 prev=actual[3][:,t-1]
 def ids(h):return rank[np.arange(1,4),np.sort(h[warm:,:6],axis=1)[:,ix]].sum(-1)
 p1,_=pred_at(real,t,prev,ids(real));p2,_=pred_at(alt,t,prev,ids(alt))
 np.testing.assert_array_equal(p1,p2)
print('real historical replay and future-mutation checks passed',flush=True)
scenarios=[('fair',0.,0,0),('early_persistent_2pct',.02,0,H),('late_persistent_5pct',.05,500,H),('transient_5pct',.05,400,500),('transient_10pct',.1,400,500)]
trials=20;summary={};all_records=[]
for i,(name,rho,on,off) in enumerate(scenarios):
 records=[]
 for j in range(trials):
  seed=538500+i*100+j
  rec=evaluate(synth(rho,on,off,seed));records.append(rec);all_records.append(rec)
 summary[name]=report(records,on,off,rho)
 print(name,json.dumps({p:{n:round(v[n]['log_gain_per_draw']['mean'],7) for n in names} for p,v in summary[name].items() if p!='combined_detections'}),flush=True)
result={'version':'V5.38','input_sha256':{n:sha(n) for n in ['history_1254.csv','result_V5_37.json','change_point_evidence_V5_37.py']},'fresh_synthetic_histories':len(all_records),'synthetic_draws':len(all_records)*(warm+H),'scored_draws':len(all_records)*H,'brier_sample_grid_zero_based':sample_grid.tolist(),'brier_scored_draws':len(all_records)*len(sample_grid),'seed_base':538500,'seed_scheme':'538500 + 100 * scenario + replicate 0..19','score_definitions':'positive gain is better vs uniform: log probability ratio per full 6-set; marginal mean squared error gain across 45 binary inclusion events, ten pre-fixed rounds per history. Gate uses previous combined E>=20, not current outcome. Bootstrap resamples whole independent histories; intervals descriptive/unadjusted.','summary':summary,'historical_reused_descriptive':{n:{'log_gain_per_draw':float(actual[0][j].mean()),'brier_gain_sampled':float(actual[1][j].mean())} for j,n in enumerate(names)},'historical_gate_active_draws':int(actual[2].sum()),'validation':'exact predictive ratios at every sampled round matched evidence increments, probability marginals sum to 6, three future-mutation checks; score all 1000 monitored rounds','elapsed_seconds':round(time.monotonic()-t0,2),'limitations':'Known artificial triple family matches detector, 20 histories per regime; Brier grid sparse, historical data reused; selected models not adjusted for prior studies; no independent real advantage or prize probability established.'}
(P/'result_V5_38.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'predictive_paths_V5_38.npz',log_gain=np.stack([r[0] for r in all_records]),brier_gain=np.stack([r[1] for r in all_records]),gates=np.stack([r[2] for r in all_records]),actual_log_gain=actual[0],actual_brier_gain=actual[1],scenarios=np.repeat([x[0] for x in scenarios],trials),seeds=np.array([538500+i*100+j for i in range(len(scenarios)) for j in range(trials)]),brier_grid=sample_grid,models=np.array(names))
print('completed',result['elapsed_seconds'],flush=True)
