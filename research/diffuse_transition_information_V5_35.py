"""V5.35 exact diffuse transition likelihoods and information-limited power.
Entirely artificial long draw histories; no future forecast or real bias claim.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,itertools,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
assert sha('quad_path_family_V5_34.py')=='108756f09c83676756686e619e0ae0aa66fff5b06003a67f55054f648f8e9c35'
assert sha('result_V5_34.json')=='ef30940e486b467cebd18bcdcb17c50ea1318ab81296fc14311aac0ef632d04a'
N=45;K=6;start=700;horizon=6000;end=start+horizon;threshold=20.
strength=np.array([.05,.1,.2,.3,.5,.75,1.])
srcw=np.array([.85/6]*6+[.15])
moves=((0,0),(1,0),(-1,0),(0,1),(0,-1))
def dest_matrix(steps):
 paths=list(itertools.product(steps,repeat=4));D=np.full((len(paths),N),N,np.int16)
 for j,path in enumerate(paths):
  for n in range(N):
   r,c=divmod(n,7)
   for dr,dc in path:
    r+=dr;c+=dc
    if not(0<=r<7 and 0<=c<7 and r*7+c<N):break
   else:D[j,n]=r*7+c
 return D
D=dest_matrix(moves);assert (D<N).sum()==18305
DD=dest_matrix(tuple(itertools.product((-1,0,1),repeat=2)))
def kernel(D,valid_only=False):
 M=np.array([np.bincount(D[:,i],minlength=N+1) for i in range(N)],float)
 if valid_only:return M[:,:N]/M[:,:N].sum(1,keepdims=True)
 return (M[:,:N]+M[:,N:]/N)/len(D)
P0=kernel(D);P1=kernel(D,True);P2=kernel(DD)
for p in (P0,P1,P2):assert np.allclose(p.sum(1),1)
# exact chi-square information for an anchor mixture versus uniform 6-sets:
# Var_U [N/K sum_{i in S} p_i] = N(N-K)/(K(N-1))*sum_i(p_i-1/N)^2.
def chi(p):
 return N*(N-K)/(K*(N-1))*np.square(p-1/N).sum(-1)
# Exhaustive toy probability and variance checks independent of formula.
p=np.arange(1,9,dtype=float);p/=p.sum();s=np.array(list(itertools.combinations(range(8),4)))
r=8/4*p[s].sum(1)
np.testing.assert_allclose(r.mean(),1)
np.testing.assert_allclose(r.var(),8*(8-4)/(4*(8-1))*np.square(p-1/8).sum())
def features(h):
 L=len(h);prev=h[start-1:L-1]
 ps=[np.einsum('i,tij->tj',srcw,p[prev]) for p in (P0,P1,P2)]
 # Learned edge matrix: fixed in advance 100 pseudo-counts on diffuse kernel, +1
 # uniform pseudo-count. Rows update only after scoring the target at t.
 counts=100*P0+1/N
 for t in range(1,start):counts[np.ix_(h[t-1],h[t,:6])]+=1
 out=np.empty((L-start,N))
 for t in range(start,L):
  q=counts[h[t-1]];q=q/q.sum(1,keepdims=True);out[t-start]=srcw@q
  counts[np.ix_(h[t-1],h[t,:6])]+=1
 ps=np.stack([*ps,out],axis=1)
 assert np.allclose(ps.sum(2),1) and ps.min()>=0
 idx=np.arange(L-start)[:,None,None];fam=np.arange(4)[None,:,None]
 signals=N/K*ps[idx,fam,h[start:,:6][:,None,:]].sum(-1)
 return signals,ps[:,0]
def evidence(signals,rho):
 # Each anchor-mixture likelihood is normalized. Known-oracle only for synthetic
 # true diffuse generator; general mixture priors fixed before outcomes.
 log=np.cumsum(np.log1p((signals[:,:,None]-1)*strength[None,None,:]),axis=0)
 diffuse=np.logaddexp(math.log(.2),math.log(.8/len(strength))+logsumexp(log[:,0],axis=1))
 general=np.logaddexp(math.log(.2),math.log(.8/(4*len(strength)))+logsumexp(log,axis=(1,2)))
 oracle=np.cumsum(np.log1p(rho*(signals[:,0]-1)))
 return np.stack([diffuse,general,oracle])
def simulate(rho,seed):
 g=np.random.default_rng(seed)
 order=np.argsort(g.random((end,N)),axis=1);h=order[:,:7].copy()
 selected=np.flatnonzero(g.random(horizon)<rho)+start
 source=g.choice(7,size=len(selected),p=srcw);path=g.integers(625,size=len(selected));fallback=g.integers(N,size=len(selected))
 for j,t in enumerate(selected):
  n=h[t-1,source[j]];v=D[path[j],n];anchor=int(v if v<N else fallback[j])
  rest=order[t][order[t]!=anchor]
  h[t,:6]=np.r_[anchor,rest[:5]];h[t,6]=rest[5]
 h[:,:6]=np.sort(h[:,:6],axis=1)
 return h
def crossing(p):
 a=np.flatnonzero(p>=math.log(threshold));return int(a[0]+1) if len(a) else None
with (P/'history_1254.csv').open(encoding='utf-8-sig') as f:
 a=np.array(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
assert np.array_equal(a[:,0],np.arange(1,1255));real=a[:,1:]-1
t0=time.monotonic();sig,pp=features(real);real_e=evidence(sig,0.)
# All four normalized predictors must remain unchanged through t when target+suffix change.
# Predictive scores at t can differ because the observed outcome changed.
for t in (900,1000,1100,1253):
 alt=real.copy();alt[t:]=(alt[t:]+11)%45
 s,q=features(alt)
 np.testing.assert_allclose(s[:t-start],sig[:t-start],rtol=0,atol=1e-12)
 np.testing.assert_array_equal(q[:t-start+1],pp[:t-start+1])
print('normalization, exact information identity, prior-only transition checks passed',flush=True)
# Independent artificial long histories. Four predetermined strengths; 24 histories each.
scenarios=[0.,.3,.6,.9];trials=24;horizons=[554,2500,6000];records=[];sample_paths=[]
for j,rho in enumerate(scenarios):
 for i in range(trials):
  seed=535000+100*j+i
  h=simulate(rho,seed);s,p=features(h);ev=evidence(s,rho)
  c=rho*rho*chi(p)
  logoracle=np.log1p(rho*(s[:,0]-1))
  rec={'rho':rho,'seed':seed,'crossing_delays':[crossing(x) for x in ev],'oracle_mean_log_gain':float(logoracle.mean()),'mean_exact_chi_square':float(c.mean()),'mean_exact_kl_upper_bound':float(np.log1p(c).mean()),'max_log_e_at_horizons':[[float(max(0,x[:k].max())) for k in horizons] for x in ev],'final_log_e':ev[:,-1].tolist()}
  records.append(rec);sample_paths.append(ev[:,99::100])
 print('artificial strength',rho,'detections',[sum(x['rho']==rho and x['crossing_delays'][k] is not None for x in records) for k in range(3)],flush=True)
def wilson(k,n):
 z=1.959963984540054;p=k/n;den=1+z*z/n;ce=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return [max(0,ce-h),min(1,ce+h)]
summary={};detectors=['diffuse_strength_grid','edge_kernel_mixture','known_generator_oracle']
for rho in scenarios:
 rs=[r for r in records if r['rho']==rho]
 stats={}
 for j,n in enumerate(detectors):
  ds=[r['crossing_delays'][j] for r in rs if r['crossing_delays'][j] is not None]
  stats[n]={'detections_at_horizons':{str(k):sum(d<=k for d in ds) for k in horizons},'wilson95_at_6000':wilson(len(ds),trials),'median_detected_delay':float(np.median(ds)) if ds else None}
 info=float(np.mean([r['oracle_mean_log_gain'] for r in rs]));ub=float(np.mean([r['mean_exact_kl_upper_bound'] for r in rs]))
 summary[str(rho)]={'histories':len(rs),'detectors':stats,'oracle_observed_mean_log_gain':info,'mean_exact_conditional_kl_upper_bound':ub,'mean_exact_conditional_chi_square':float(np.mean([r['mean_exact_chi_square'] for r in rs])),'illustrative_log20_divided_by_oracle_mean':math.log(20)/info if info>0 else None}
result={'version':'V5.35','scope':'artificial diffuse path sensitivity and information bounds; real historical scores descriptive only; no actual draw bias or prediction claim','input_sha256':{n:sha(n) for n in ['history_1254.csv','movement625.py','quad_path_family_V5_34.py','result_V5_34.json']},'cardinal_paths':len(D),'diagonal_paths':len(DD),'learned_prior_pseudocounts':101,'strength_grid':strength.tolist(),'change_round':start+1,'post_change_horizon':horizon,'horizons':horizons,'synthetic_histories':len(records),'total_synthetic_draws':len(records)*end,'summary':summary,'historical_reused_descriptive':{n:{'max_e':float(math.exp(max(0,real_e[j].max()))),'final_e':float(math.exp(real_e[j,-1])),'crossing':crossing(real_e[j])} for j,n in enumerate(detectors[:2])},'historical_mean_unit_anchor_chi_square':float(chi(pp).mean()),'exact_information_identity':'For conditional diffuse anchor p and strength rho, chi-square = rho^2*N*(N-K)/(K*(N-1))*sum(p_i-1/N)^2, and KL <= log(1+chi-square). Oracle log gain measured by simulation, log(20)/mean is only illustrative, not expected detection time.','causality_targets':[901,1001,1101,1254],'limits':'Known oracle has privileged generator strength. Synthetic 24 per scenario; horizons longer than observed real record. Detector families are separately exploratory, no real bias conclusion. Normalized pre-fixed mixtures obey e-process anytime bound under independent fair draws.','records':records,'elapsed_seconds':round(time.monotonic()-t0,2)}
(P/'result_V5_35.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'evidence_samples_V5_35.npz',synthetic_log_e_every100=np.stack(sample_paths),historical_log_e=real_e,scenarios=np.array([r['rho'] for r in records]),seeds=np.array([r['seed'] for r in records]))
print(json.dumps({'summary':summary,'historical':result['historical_reused_descriptive'],'elapsed_seconds':result['elapsed_seconds']},indent=2))
