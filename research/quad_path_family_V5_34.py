"""V5.34 exact triple, quadruple, and 625 path evidence families.
Controlled artificial power only, no future prediction or real bias claim.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,itertools,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
assert sha('result_V5_33.json')=='24cceec3293d472813abd4310fd24be9048f2e1586df4da4d5dfe7a779569467'
N=45;start=700;end=1254;R=end-start;threshold=20.;strength=np.array([.002,.005,.01,.02,.05,.1,.3])
uniform=.2;loguniform=math.log(uniform);logmass=math.log((1-uniform)/len(strength))
names=['triple','quad','path','combined']
# Colexicographic ranks are a bijection of all k-subsets of 45.
rank=np.array([[math.comb(n,j) if n>=j else 0 for n in range(N)] for j in range(5)],dtype=int)
def motif_e(h,k,check=False):
 K=math.comb(N,k);ix=np.array(list(itertools.combinations(range(6),k)))
 tr=np.sort(h[start:end,:6],axis=1)[:,ix]
 ids=rank[np.arange(1,k+1),tr].sum(-1)
 assert ids.min()>=0 and ids.max()<K
 counts=np.zeros(K,dtype=np.int16);hist=np.zeros(R+1,int);hist[0]=K
 miss=np.log1p(-strength);dif=np.log(1-strength+strength*K/math.comb(6,k))-miss
 out=np.empty(R);cmx=0
 for i,row in enumerate(ids):
  old=counts[row];cmx=max(cmx,int(old.max())+1);hh=np.bincount(old,minlength=cmx+1)
  hist[:len(hh)]-=hh;hist[1:len(hh)]+=hh[:-1];counts[row]+=1
  v=np.flatnonzero(hist[:cmx+1])
  amount=logsumexp(np.log(hist[v])[:,None]+(i+1)*miss[None,:]+v[:,None]*dif[None,:],axis=0)-math.log(K)
  out[i]=np.logaddexp(loguniform,logmass+logsumexp(amount))
  if check and i in (0,9,99,R-1):
   assert len(set(row))==math.comb(6,k) and np.array_equal(hist,np.bincount(counts,minlength=R+1))
   amount2=logsumexp((i+1)*miss[None,:]+counts[:,None]*dif[None,:],axis=0)-math.log(K)
   np.testing.assert_allclose(amount,amount2,rtol=0,atol=1e-10)
 return out
# All 625 cardinal/standstill paths. Uniform redistribution on invalid path.
moves=((0,0),(1,0),(-1,0),(0,1),(0,-1));D=np.full((625,45),45,int)
for j,path in enumerate(itertools.product(moves,repeat=4)):
 for n in range(45):
  r,c=divmod(n,7)
  for dr,dc in path:
   r+=dr;c+=dc
   if not(0<=r<7 and 0<=c<7 and r*7+c<45):break
  else:D[j,n]=r*7+c
assert int((D<45).sum())==18305
srcw=np.array([.85/6]*6+[.15]);allnums=np.arange(45)
def path_e(h,check=False):
 y=np.zeros((len(h),46));y[np.arange(len(h))[:,None],h[:,:6]]=1;y[:,45]=6/45
 dest=D[:,h[start-1:end-1]].transpose(1,0,2)
 score=(y[np.arange(start,end)[:,None,None],dest]*srcw).sum(2)*45/6
 # 20% uniform, 40% independent fixed path experts, 40% uniform mean over paths.
 # Both individual path and mean path define normalized conditional anchor distributions.
 avg=score.mean(1)
 out=loguniform+np.zeros(R)
 for s in strength:
  individual=np.cumsum(np.log1p(s*(score-1)),axis=0)
  li=logsumexp(individual,axis=1)-math.log(625)
  la=np.cumsum(np.log1p(s*(avg-1)))
  out=np.logaddexp(out,math.log(.4/len(strength))+li)
  out=np.logaddexp(out,math.log(.4/len(strength))+la)
 if check:
  for t in (0,99,R-1):
   source=dest[t]
   p=np.stack([np.bincount(source[j],weights=srcw,minlength=46) for j in range(625)])
   p=p[:,:45]+p[:,45:]/45
   np.testing.assert_allclose(p.sum(1),1)
   np.testing.assert_allclose(p[:,h[start+t,:6]].sum(1)*45/6,score[t],rtol=0,atol=1e-12)
 return out
def families(h,check=False):
 out=np.stack([motif_e(h,3,check),motif_e(h,4,check),path_e(h,check)])
 return np.vstack([out,logsumexp(out,axis=0)-math.log(3)])
def crossing(path,thr=20.):
 p=np.flatnonzero(path>=math.log(thr));return int(p[0]+1) if len(p) else None
# Exact toy normalization and combinadic uniqueness.
for k in (3,4):
 s=np.array(list(itertools.combinations(range(N),k)));r=rank[np.arange(1,k+1),s].sum(1)
 assert np.array_equal(np.sort(r),np.arange(math.comb(N,k)))
 toy=list(itertools.combinations(range(8),6));a=list(range(k));q=np.array([1-.05+.05*math.comb(8,k)/math.comb(6,k)*int(set(a)<=set(x)) for x in toy])
 assert np.isclose(q.mean(),1)
with (P/'history_1254.csv').open(encoding='utf-8-sig') as f:
 a=np.array(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
assert np.array_equal(a[:,0],np.arange(1,end+1));real=a[:,1:]-1
t0=time.monotonic();actual=families(real,True)
prior=np.load(P/'evidence_paths_V5_33.npz')
np.testing.assert_allclose(actual[0],prior['real_log_e_path'],rtol=0,atol=1e-10)
for t in [900,1000,1100,1253]:
 alt=real.copy();alt[t:]=(alt[t:]+11)%45
 np.testing.assert_allclose(actual[:,:t-start],families(alt)[:,:t-start],rtol=0,atol=1e-10)
print('triple replay, quadruple/path checks, four causality targets passed',flush=True)
# Independent seeds after V5.33; artificial anchors unknown to detectors.
scenarios=[('fair','uniform',0.),('triple_2pct','triple',.02),('quad_2pct','quad',.02),('quad_10pct','quad',.1),('diffuse_path_30pct','diffuse_path',.3),('fixed_path_30pct','fixed_path',.3)]
trials=32
def generate(kind,rho,seed):
 g=np.random.default_rng(seed);m=4 if kind=='quad' else 3
 core=g.choice(45,m,replace=False);pid=g.integers(625)
 order=np.argsort(g.random((end,45)),axis=1);h=order[:,:7].copy()
 force=np.flatnonzero(g.random(R)<rho)+start
 # Forced motif or path anchor then uniform remaining labels, bonus next available.
 for t in force:
  if kind=='quad' or kind=='triple':anchor=core
  elif kind in ('diffuse_path','fixed_path'):
   n=h[t-1,g.choice(7,p=srcw)]
   # Prior main ordering is exchangeable for the source weights, bonus at last.
   j=g.integers(625) if kind=='diffuse_path' else pid
   dest=D[j,n];anchor=np.array([dest if dest<45 else g.integers(45)])
  else:continue
  rest=order[t][~np.isin(order[t],anchor)];h[t,:6]=np.r_[anchor,rest[:6-len(anchor)]];h[t,6]=rest[6-len(anchor)]
 h[:,:6]=np.sort(h[:,:6],axis=1)
 assert np.all(np.diff(np.sort(h,axis=1),axis=1)>0)
 return h
def wilson(k,n):
 z=1.959963984540054;p=k/n;den=1+z*z/n;ce=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return [max(0,ce-h),min(1,ce+h)]
records=[];paths=[]
for i,(name,kind,rho) in enumerate(scenarios):
 for j in range(trials):
  seed=534000+100*i+j
  p=families(generate(kind,rho,seed));paths.append(p)
  records.append({'scenario':name,'seed':seed,'crossings_e20':[crossing(v) for v in p],'crossings_family_bonferroni_e60':[crossing(v,60) for v in p[:3]],'max_log_e':np.maximum(0,p.max(1)).tolist()})
 print(name, [sum(r['scenario']==name and r['crossings_e20'][j] is not None for r in records) for j in range(4)],flush=True)
summary={}
for name,kind,rho in scenarios:
 rs=[x for x in records if x['scenario']==name]
 out={}
 for j,n in enumerate(names):
  ds=[r['crossings_e20'][j] for r in rs if r['crossings_e20'][j] is not None]
  v={'detected':len(ds),'rate':len(ds)/trials,'wilson95':wilson(len(ds),trials),'median_delay_detected_only':float(np.median(ds)) if ds else None}
  if j<3:v['detected_at_familywise_e60']=sum(r['crossings_family_bonferroni_e60'][j] is not None for r in rs)
  out[n]=v
 summary[name]={'artificial_anchor_kind':kind,'artificial_anchor_probability':rho,'histories':len(rs),'detectors':out,'any_family_e60':sum(any(x is not None for x in r['crossings_family_bonferroni_e60']) for r in rs)}
result={'version':'V5.34','scope':'controlled independent synthetic histories, exhaustive triple/quad experts and 625 path experts; no real bias claim or prediction','input_sha256':{n:sha(n) for n in ['history_1254.csv','movement625.py','result_V5_33.json','evidence_paths_V5_33.npz']},'triple_experts':math.comb(45,3),'quad_experts':math.comb(45,4),'path_experts':625,'valid_number_path_pairs':int((D<45).sum()),'strength_grid':strength.tolist(),'threshold':20,'familywise_threshold':60,'combined_rule':'equal prior mixture of 3 normalized evidence families; threshold 20; individual families threshold 60 for simultaneous examination','synthetic_histories':len(records),'synthetic_draws':len(records)*end,'change_round':start+1,'post_change_rounds':R,'summary':summary,'historical_reused_descriptive':{n:{'max_e':float(np.exp(max(0,actual[j].max()))),'final_e':float(np.exp(actual[j,-1])),'crossing':crossing(actual[j])} for j,n in enumerate(names)},'normalization_tests':'all combinadic ranks unique; tiny likelihood normalization; full-array versus histogram for actual 3/4; 625 conditional anchor normalization; exact V5.33 real triplet path internally reproduced','causality_targets':[901,1001,1101,1254],'limitations':'synthetic conditions constructed to match families; 32 repetitions per scenario limit precision; historical reuse cannot establish real prediction or confirm absence of bias; only the pre-fixed combined rule or e60 familywise rule has 5% anytime null bound under fair independent draws','records':records,'elapsed_seconds':round(time.monotonic()-t0,2)}
(P/'result_V5_34.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'evidence_paths_V5_34.npz',synthetic_log_e=np.stack(paths),historical_log_e=actual,scenarios=np.array([r['scenario'] for r in records]),seeds=np.array([r['seed'] for r in records]),detectors=np.array(names))
print(json.dumps({'summary':summary,'historical':result['historical_reused_descriptive'],'elapsed_seconds':result['elapsed_seconds']},indent=2))
