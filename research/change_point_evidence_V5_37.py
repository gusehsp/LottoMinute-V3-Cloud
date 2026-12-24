"""V5.37 exact mixture over change starts and finite durations.
Synthetic transient/persistent anchors, not real draw bias or future predictions.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,itertools,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
assert sha('result_V5_36.json')=='298b9e6b283c585a0f4a4e6962efa30dac3313f2659356ed069c0f64b6ed1129'
assert sha('evidence_paths_V5_33.npz')=='138b130262a0101d92777d64377256b441b1ffa3a53f9c90cbfd16bb90cf9b06'
N=45;K=math.comb(N,3);warm=700;H=1000
starts=np.arange(0,H,25);durations=np.array([50,100,200,400,H])
strength=np.array([.002,.005,.01,.02,.05,.1,.3]);uniform=.2;threshold=20.
miss=np.log1p(-strength);diff=np.log(1-strength+strength*K/math.comb(6,3))-miss
loguniform=math.log(uniform);logmass=math.log((1-uniform)/len(strength))
ix=np.array(list(itertools.combinations(range(6),3)))
rank=np.array([[math.comb(n,j) if n>=j else 0 for n in range(N)] for j in range(4)])
names=['fixed_start','restart_mixture','finite_window_mixture','combined']
def score(h,check=False):
 # h is scored after the 700 initial fair draws. All start/duration candidates and
 # prior masses are fixed for the 1000-step monitoring horizon, including starts
 # not reached yet (their current evidence equals one).
 T=len(h)-warm
 tr=np.sort(h[warm:,:6],axis=1)[:,ix]
 ids=rank[np.arange(1,4),tr].sum(-1)
 counts=np.zeros((len(starts),K),np.int16);hist=np.zeros((len(starts),H+1),int);hist[:,0]=K
 latest=np.zeros(len(starts));window=np.zeros((len(starts),len(durations)));out=np.empty((4,T))
 cmx=0
 for t,rr in enumerate(ids):
  a=int(np.searchsorted(starts,t,side='right'));rows=np.arange(a)[:,None]
  old=counts[rows,rr];cmx=max(cmx,int(old.max())+1)
  counts[rows,rr]=old+1
  np.add.at(hist,(rows,old),-1);np.add.at(hist,(rows,old+1),1)
  elapsed=t-starts[:a]+1
  with np.errstate(divide='ignore'):
   loghist=np.log(hist[:a,:cmx+1])
  # exact sufficient-statistic likelihood for every start and every strength
  v=loghist[:,:,None]+elapsed[:,None,None]*miss[None,None,:]+np.arange(cmx+1)[None,:,None]*diff[None,None,:]
  lk=logsumexp(v,axis=1)-math.log(K)
  val=np.logaddexp(loguniform,logmass+logsumexp(lk,axis=1))
  latest[:a]=val
  # when a duration ends, keep its likelihood fixed forever; future starts = 1.
  running=elapsed[:,None]<=durations[None,:]
  window[:a]=np.where(running,val[:,None],window[:a])
  out[:3,t]=[latest[0],logsumexp(latest)-math.log(len(starts)),logsumexp(window)-math.log(window.size)]
  out[3,t]=logsumexp(out[:3,t])-math.log(3)
  if check and t in (0,25,99,T-1):
   for j in (0,a-1):
    assert np.array_equal(hist[j],np.bincount(counts[j],minlength=H+1))
    direct=logsumexp(elapsed[j]*miss[None,:]+counts[j,:,None]*diff[None,:],axis=0)-math.log(K)
    np.testing.assert_allclose(val[j],np.logaddexp(loguniform,logmass+logsumexp(direct)),rtol=0,atol=1e-10)
 return out
def crossing(x):
 p=np.flatnonzero(x>=math.log(threshold));return int(p[0]+1) if len(p) else None
# Small universe exact expert expectation = 1. Fixed start, stop, and mixture
# preserve this under fair independent draws. Check a two-step window enumeration.
draws=list(itertools.combinations(range(7),4));rho=.1;motif={0,1,2}
ratio=np.array([1-rho+rho*math.comb(7,3)/math.comb(4,3)*int(motif<=set(x)) for x in draws])
assert np.isclose(ratio.mean(),1)
np.testing.assert_allclose((ratio[:,None]*ratio[None,:]).mean(),1)
np.testing.assert_allclose((.5*ratio[:,None]+.5*ratio[None,:]).mean(),1)
with (P/'history_1254.csv').open(encoding='utf-8-sig') as f:
 a=np.array(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
assert np.array_equal(a[:,0],np.arange(1,1255));real=a[:,1:]-1
t0=time.monotonic();actual=score(real,True)
z=np.load(P/'evidence_paths_V5_33.npz')
np.testing.assert_allclose(actual[0],z['real_log_e_path'],rtol=0,atol=1e-10)
for t in [900,1000,1100,1253]:
 alt=real.copy();alt[t:]=(alt[t:]+11)%45
 np.testing.assert_allclose(actual[:,:t-warm],score(alt)[:,:t-warm],rtol=0,atol=1e-10)
print('fixed start replay, mixture normalization, causality checks passed',flush=True)
# Independent synthetic histories; no later selection of starts or durations.
scenarios=[('fair',0.,0,0),('early_persistent_2pct',.02,0,H),('late_persistent_5pct',.05,500,H),('transient_5pct',.05,400,500),('transient_10pct',.1,400,500)]
trials=24
def synth(rho,on,off,seed):
 g=np.random.default_rng(seed);core=g.choice(N,3,replace=False);order=np.argsort(g.random((warm+H,N)),axis=1);h=order[:,:7].copy()
 selected=np.flatnonzero(g.random(off-on)<rho)+warm+on
 for t in selected:
  rem=order[t][~np.isin(order[t],core)];h[t,:6]=np.r_[core,rem[:3]];h[t,6]=rem[3]
 return h
def wilson(k,n):
 z=1.959963984540054;p=k/n;den=1+z*z/n;ce=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return [max(0,ce-h),min(1,ce+h)]
records=[];paths=[]
for i,(name,rho,on,off) in enumerate(scenarios):
 for j in range(trials):
  seed=537500+100*i+j
  path=score(synth(rho,on,off,seed));paths.append(path)
  ds=[crossing(v) for v in path]
  records.append({'scenario':name,'seed':seed,'onset_monitored_round':on+1 if rho else None,'end_monitored_round':off if rho else None,'crossings':ds,'pre_onset':[v is not None and v<=on for v in ds],'detected_during_active':[rho>0 and v is not None and on<v<=off for v in ds],'detected_after_end':[rho>0 and v is not None and v>off for v in ds]})
 print(name,[sum(x['scenario']==name and x['crossings'][j] is not None for x in records) for j in range(4)],flush=True)
summary={}
for name,rho,on,off in scenarios:
 rs=[x for x in records if x['scenario']==name];ds={}
 for j,n in enumerate(names):
  d=[r['crossings'][j] for r in rs if r['crossings'][j] is not None];delay=[x-on for x in d if x>on] if rho else []
  ds[n]={'ever_detected':len(d),'wilson95':wilson(len(d),trials),'pre_onset_detections':sum(r['pre_onset'][j] for r in rs),'during_active':sum(r['detected_during_active'][j] for r in rs),'after_end':sum(r['detected_after_end'][j] for r in rs),'median_delay_after_onset_detected_only':float(np.median(delay)) if delay else None}
 summary[name]={'artificial_anchor_probability':rho,'onset':on+1 if rho else None,'end':off if rho else None,'histories':len(rs),'detectors':ds}
result={'version':'V5.37','scope':'exact normalized change-point and finite-duration mixture, artificial power only; actual history repeatedly explored, not independent confirmation','input_sha256':{n:sha(n) for n in ['history_1254.csv','result_V5_36.json','evidence_paths_V5_33.npz']},'motifs':K,'strength_grid':strength.tolist(),'start_candidates':len(starts),'start_step':25,'duration_candidates':durations.tolist(),'window_experts':len(starts)*len(durations),'uniform_prior':uniform,'threshold_e':threshold,'synthetic_histories':len(records),'synthetic_draws':len(records)*(warm+H),'warmup':warm,'monitor_horizon':H,'summary':summary,'historical_reused_descriptive':{n:{'max_e':float(np.exp(max(0,actual[j].max()))),'final_e':float(np.exp(actual[j,-1])),'crossing':crossing(actual[j])} for j,n in enumerate(names)},'causality_targets':[901,1001,1101,1254],'normalization':'toy exact expectation; fixed start V5.33 evidence reproduced; every change start/duration masked prospectively; e-process mixture under fixed fair null, evidence threshold20 for joint mixture','limitations':'Synthetic 24 per scenario, detection delay conditional on detection, pre-onset crossing not counted as detecting artificial bias; individual variants descriptive, combined fixed mixture controls anytime false alarm under fair null. Artificial anchor probability is not real lottery bias; no prospective tickets.','records':records,'elapsed_seconds':round(time.monotonic()-t0,2)}
(P/'result_V5_37.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'change_evidence_V5_37.npz',synthetic_log_e=np.stack(paths),actual_log_e=actual,scenario=np.array([r['scenario'] for r in records]),seeds=np.array([r['seed'] for r in records]),detectors=np.array(names))
print(json.dumps({'summary':summary,'historical':result['historical_reused_descriptive'],'elapsed_seconds':result['elapsed_seconds']},indent=2))
