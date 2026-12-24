"""Exact normalized 625-path, triple, quad, shape-component prequential audit.
Historical reuse and fully synthetic fair histories. No new future predictions.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,itertools,math,json,hashlib,time,sys
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
sys.path.insert(0,str(P))
from movement625 import matrix
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
assert sha('history_1254.csv')=='d147ca0a56c6d01b12537c554696929038c1fb6134f00a05a3fa4ca93fa53948'
with (P/'history_1254.csv').open(encoding='utf-8-sig') as f:
 a=np.asarray(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
assert np.array_equal(a[:,0],np.arange(1,1255));a=a[:,1:]-1
assert all(len(set(r))==7 and min(r)>=0 and max(r)<45 for r in a)
# Enumerate 625 four-step paths separately, invalid paths map to a uniform anchor.
moves=((0,0),(1,0),(-1,0),(0,1),(0,-1));paths=list(itertools.product(moves,repeat=4))
D=np.full((625,45),45,dtype=int)
for j,path in enumerate(paths):
 for n in range(45):
  r,c=divmod(n,7)
  for dr,dc in path:
   r+=dr;c+=dc
   if not(0<=r<7 and 0<=c<7 and r*7+c<45):break
  else:D[j,n]=r*7+c
M=np.array([np.bincount(D[:,i],minlength=46)[:45] for i in range(45)])
assert np.array_equal(M,matrix()) and int(M.sum())==18305
srcw=np.array([.85/6]*6+[.15]);uni=np.ones(45)*6/45
xy=np.stack([np.arange(45)//7,np.arange(45)%7],1)
dist=((xy[:,None]-xy)**2).sum(2);adj=(abs(xy[:,None]-xy).max(2)==1)
ix={k:np.array(list(itertools.combinations(range(6),k))) for k in (2,3,4)}
pp=ix[2];names=['uniform','path625_fixed','path625_learned','triple','quad','shape_pair','fixed_mixture','online_mixture']
component_names=names[1:6];alpha=.05;start=700;test=900;end=1254;R=end-test
null_seeds=list(range(530001,530017));ticket_seeds=[53011,53012,53013]
def anchor_prob(motif,w,n=45):
 k=motif.shape[1];inc=np.bincount(motif.ravel(),weights=np.repeat(w,k),minlength=n)
 q=(6-k)/(n-k)
 return q+(1-q)*inc
def ratio(target,motif,w,n=45,kdraw=6):
 k=motif.shape[1]
 return w[np.isin(motif,target).all(1)].sum()*math.comb(n,k)/math.comb(kdraw,k)
def probabilities(h,t,sh,rolling):
 prior=h[:t];source=D[:,prior[-1]]
 def path_anchor(w):
  q=np.bincount(source.ravel(),weights=(w[:,None]*srcw).ravel(),minlength=46)
  p=q[:45]+q[45]/45;assert np.isclose(p.sum(),1)
  return np.arange(45)[:,None],p
 raw=rolling[t]-rolling[t-100]
 w=np.exp(raw-raw.max());w/=w.sum()
 pools=[path_anchor(np.ones(625)/625),path_anchor(w)]
 for k in (3,4):
  pool=np.sort(prior[-50:,:6][:,ix[k]].reshape(-1,k),axis=1)
  geom=sum(adj[pool[:,i],pool[:,j]] for i,j in itertools.combinations(range(k),2))
  w=np.exp(.2*geom/math.comb(k,2));w/=w.sum();pools.append((pool,w))
 near=np.argsort(np.abs(sh[:t-1]-sh[t-1]).sum(1),kind='stable')[:20]
 assert max(near+1)<t
 pool=np.sort(prior[near+1,:6][:,pp].reshape(-1,2),axis=1);pools.append((pool,np.ones(len(pool))/len(pool)))
 return pools
def prep(h):
 sh=np.sort(dist[h[:,pp[:,0]],h[:,pp[:,1]]],axis=1)
 y=np.zeros((len(h),46));y[np.arange(len(h))[:,None],h[:,:6]]=1/6;y[:,45]=1/45
 # rolling[t] contains scores for transitions with target row < t; row 0 no predecessor.
 vals=np.zeros((len(h),625))
 dest=D[:,h[:-1]].transpose(1,0,2)
 vals[1:]=(y[np.arange(1,len(h))[:,None,None],dest]*srcw).sum(2)
 rolling=np.vstack([np.zeros((1,625)),np.cumsum(vals,axis=0)])
 return sh,rolling
# Exhaustive normalization plus marginals for 8-label, 6-number toy.
toy=np.array([[0,1],[1,2],[2,3]]);w=np.array([.2,.3,.5]);draws=list(itertools.combinations(range(8),6))
r=np.array([ratio(d,toy,w,8) for d in draws]);assert np.isclose(r.mean(),1)
marg=np.eye(8)[np.array(draws)].sum(1);np.testing.assert_allclose((r[:,None]*marg).mean(0),anchor_prob(toy,w,8))
sh,rolling=prep(a)
# Mutate target and suffix. Finer than just changing direct prefix because precomputed
# shape and rolling transition arrays are recalculated.
cuts=[700,900,1000,1100,1253]
for t in cuts:
 alt=a.copy();alt[t:]=(alt[t:]+17)%45
 ss,rr=prep(alt);p=probabilities(a,t,sh,rolling);q=probabilities(alt,t,ss,rr)
 assert all(np.array_equal(x,u) and np.array_equal(y,v) for (x,y),(u,v) in zip(p,q))
print('path enumeration, exact normalization, and causality checks passed',flush=True)
def run(h,simulate=False):
 sh,roll=prep(h);weights=np.ones(6)/6;results=[];n=len(names)
 counts=np.zeros((2,4),int);sums=np.zeros(2,int)
 for t in range(start,end):
  pools=probabilities(h,t,sh,roll)
  anch=np.stack([anchor_prob(m,w) for m,w in pools])
  assert np.allclose(anch.sum(1),6)
  comp_ratio=np.array([ratio(h[t,:6],m,w) for m,w in pools])
  base_r=np.r_[1,(1-alpha)+alpha*comp_ratio]
  base_m=np.vstack([uni,(1-alpha)*uni+alpha*anch])
  rr=np.r_[base_r,base_r[1:].mean(),weights@base_r]
  mm=np.vstack([base_m,base_m[1:].mean(0),weights@base_m])
  assert np.all(rr>=1-alpha-1e-12) and np.allclose(mm.sum(1),6)
  y=np.zeros(45);y[h[t,:6]]=1
  score=np.stack([np.log(rr),np.mean((mm-y)**2,axis=1),mm@y],axis=1)
  if t>=test:
   results.append(score)
   if simulate:
    for seed in ticket_seeds:
     for j in range(5):
      rng=np.random.default_rng(np.random.SeedSequence([seed,t,j]));order=rng.permutation(45);control=order[:6]
      c=rng.choice(6,p=weights);motif=np.array([],int)
      if c and rng.random()<alpha:
       m,w=pools[c-1];motif=m[rng.choice(len(m),p=w)]
      pred=np.r_[motif,order[~np.isin(order,motif)][:6-len(motif)]]
      for i,z in enumerate((pred,control)):
       assert len(set(z))==6
       hit=int(y[z].sum());bon=h[t,6] in z
       sums[i]+=hit;counts[i]+=[hit>=4,hit>=5,hit==6,hit==5 and bon]
  weights*=base_r;weights/=weights.sum()
 return np.array(results),weights,counts,sums
def synth(seed):
 g=np.random.default_rng(seed);v=np.argsort(g.random((end,45)),axis=1)[:,:7]
 return np.column_stack([np.sort(v[:,:6],axis=1),v[:,6]])
t0=time.monotonic()
obs,last,counts,sums=run(a,True)
print('historical exact scores',obs.mean(0)[:,0].tolist(),flush=True)
null=[]
for i,s in enumerate(null_seeds):
 vals,*_=run(synth(s));null.append(vals.mean(0))
 if (i+1)%4==0:print('synthetic histories',i+1,'/',len(null_seeds),flush=True)
N=np.stack(null);O=obs.mean(0);rng=np.random.default_rng(53090);bsidx=((rng.integers(R,size=(5000,math.ceil(R/20),1))+np.arange(20))%R).reshape(5000,-1)[:,:R]
summary={}
for j,name in enumerate(names):
 log=obs[:,j,0];delta=(obs[:,j,1]-obs[:,0,1]);q=log[bsidx].mean(1)
 summary[name]={'mean_log_gain':float(O[j,0]),'brier':float(O[j,1]),'brier_delta':float(delta.mean()),'exact_expected_matches_on_outcomes':float(O[j,2]),'log_ci95':np.quantile(q,[.025,.975]).tolist(),'log_bonferroni_ci':np.quantile(q,[.05/14,1-.05/14]).tolist(),'synthetic_mean_log_gain':float(N[:,j,0].mean()),'synthetic_mean_brier':float(N[:,j,1].mean()),'synthetic_log_range':np.quantile(N[:,j,0],[.025,.975]).tolist()}
result={'version':'V5.30','scope':'historical reuse and 16 fully synthetic histories; exact normalized anchor mixtures and prior-only scores; no independent prospective evidence','input_sha256':{f:sha(f) for f in ['history_1254.csv','movement625.py','verify_V10023419.py','verify_V10023438.py','result_V5_29.json']},'valid_paths':int(M.sum()),'path_sequences':625,'score_training':[701,900],'test_rounds':[901,1254],'anchor_mass':alpha,'strategies':names,'synthetic_histories':len(null_seeds),'synthetic_seeds':null_seeds,'synthetic_draws':end*len(null_seeds),'causality_targets':[t+1 for t in cuts],'normalization_test':'exact small universe total and first-order marginals; all 45 marginals sum 6 every round','summary':summary,'online_weights_at_end':dict(zip(names[:6],last.tolist())),'historical_samples':{'seeds':ticket_seeds,'tickets_per_arm':R*len(ticket_seeds)*5,'arms':['online_mixture','uniform'],'counts_metrics':['four_plus','five_plus','first','second'],'counts':counts.tolist(),'mean_matches':(sums/(R*len(ticket_seeds)*5)).tolist()},'limits':'historical data reused; pointwise and seven-way bootstrap intervals exploratory; 16 synthetic repeats insufficient for precise significance; no future draw generated','elapsed_seconds':round(time.monotonic()-t0,2),'numpy_version':np.__version__}
(P/'result_V5_30.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'score_arrays.npz',historical_round_scores=obs,synthetic_means=N,strategies=np.array(names))
print(json.dumps(result,indent=2))
