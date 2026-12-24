"""V5.33 exact all-triple sequential test. Artificial power only; no forecasts.
Uniform prior across all 14,190 tris; fixed strength mixture and threshold.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import ast,csv,itertools,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
assert sha('controlled_power_V5_32.py')=='e74970a1ba0bf10968f6ee05999761ce09940c397927d2e3844bcea1a4554e47'
assert sha('result_V5_32.json')=='21ac92972e04137ba080e66ff01bb450a64b10fa80b21c6c96bbabcf382e6031'
prior=json.loads((P/'result_V5_32.json').read_text())
N=45;K=math.comb(N,3);start=700;end=1254;R=end-start
strength=np.array([.002,.005,.01,.02,.05,.1,.3])
uniform_prior=.2;threshold=20.;logthreshold=math.log(threshold)
triples=np.array(list(itertools.combinations(range(N),3)),int);assert len(triples)==14190
lookup=np.full((N,N,N),-1,int)
lookup[triples[:,0],triples[:,1],triples[:,2]]=np.arange(K)
ix=np.array(list(itertools.combinations(range(6),3)))
logmiss=np.log1p(-strength)
loghit=np.log(1-strength+strength*K/math.comb(6,3))
logdiff=loghit-logmiss
def e_path(h,check=False):
 main=np.sort(h[start:end,:6],axis=1);tr=main[:,ix]
 ids=lookup[tr[:,:,0],tr[:,:,1],tr[:,:,2]]
 assert np.all(ids>=0)
 counts=np.zeros(K,dtype=np.int16);hist=np.zeros(R+1,int);hist[0]=K
 out=np.empty(R,float);cmx=0
 for i,row in enumerate(ids):
  old=counts[row];cmx=max(cmx,int(old.max())+1)
  # exactly 20 different triples per draw.
  assert len(set(row))==20
  hh=np.bincount(old,minlength=cmx+1)
  hist[:len(hh)]-=hh;hist[1:len(hh)]+=hh[:-1]
  # hh[-1] always zero since cmx >= max(old)+1.
  counts[row]+=1
  if check:assert np.array_equal(hist,np.bincount(counts,minlength=R+1))
  k=np.flatnonzero(hist[:cmx+1])
  logcomponents=logsumexp(np.log(hist[k])[:,None]+(i+1)*logmiss[None,:]+k[:,None]*logdiff[None,:],axis=0)-math.log(K)
  out[i]=np.logaddexp(math.log(uniform_prior),math.log((1-uniform_prior)/len(strength))+logsumexp(logcomponents))
  if check and i in (0,9,99,R-1):
   direct=logsumexp((i+1)*logmiss[None,:]+counts[:,None]*logdiff[None,:],axis=0)-math.log(K)
   ref=np.logaddexp(math.log(uniform_prior),math.log((1-uniform_prior)/len(strength))+logsumexp(direct))
   np.testing.assert_allclose(out[i],ref,rtol=0,atol=1e-10)
 return out
def crossing(path):
 p=np.flatnonzero(path>=logthreshold);return int(p[0]+1) if len(p) else None
# Small-universe exact normalization and martingale predictive identity.
tiny=np.array(list(itertools.combinations(range(8),3)));draws=np.array(list(itertools.combinations(range(8),4)))
rho=.02;compat=np.all(np.any(draws[:,None,:,None]==tiny[None,:,None,:],axis=2),axis=2)
rr=1-rho+rho*math.comb(8,3)/math.comb(4,3)*compat
np.testing.assert_allclose(rr.mean(0),1)
post=np.arange(1,len(tiny)+1,dtype=float);post/=post.sum()
np.testing.assert_allclose((rr@post).mean(),1)
# Load V5.32 generator only; exact original random stream for replay.
moves=((0,0),(1,0),(-1,0),(0,1),(0,-1));D=np.full((625,45),45,int)
for j,path in enumerate(itertools.product(moves,repeat=4)):
 for n in range(45):
  r,c=divmod(n,7)
  for dr,dc in path:
   r+=dr;c+=dc
   if not(0<=r<7 and 0<=c<7 and r*7+c<45):break
  else:D[j,n]=r*7+c
assert int((D<45).sum())==18305
srcw=np.array([.85/6]*6+[.15]);allnums=np.arange(45);allweights=np.ones(625)/625
tree=ast.parse((P/'controlled_power_V5_32.py').read_text())
fn=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='generate']
exec(compile(ast.Module(body=fn,type_ignores=[]),'v532_generator','exec'))
# New independent histories: identical laws but vectorized direct generation for fair/triple,
# original generator for sequential path. Independent new seed namespace.
def new_history(kind,rho,seed):
 if kind=='path':return generate(kind,rho,seed)[0]
 g=np.random.default_rng(seed);core=g.choice(45,3,replace=False)
 order=np.argsort(g.random((end,45)),axis=1);h=order[:,:7].copy()
 force=np.flatnonzero(g.random(end-start)<rho)+start
 if kind=='triple' and len(force):
  for t in force:
   rest=order[t][~np.isin(order[t],core)]
   h[t,:6]=np.r_[core,rest[:3]];h[t,6]=rest[3]
 h[:,:6]=np.sort(h[:,:6],axis=1)
 assert np.all(np.diff(np.sort(h,axis=1),axis=1)>0)
 return h
def wilson(k,n):
 z=1.959963984540054;p=k/n;den=1+z*z/n;ce=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return [max(0,ce-h),min(1,ce+h)]
with (P/'history_1254.csv').open(encoding='utf-8-sig') as f:
 h=np.array(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
assert np.array_equal(h[:,0],np.arange(1,end+1));real=h[:,1:]-1
t0=time.monotonic();actual=e_path(real,True)
# Future mutation leaves evidence paths unchanged up to the previous observed outcome.
for t in [900,1000,1100,1253]:
 alt=real.copy();alt[t:]=(alt[t:]+11)%45
 np.testing.assert_array_equal(actual[:t-start],e_path(alt)[:t-start])
print('all triple normalization and causal checks passed',flush=True)
scenarios=[('fair','uniform',0.),('triple_2pct','triple',.02),('triple_10pct','triple',.10),('triple_30pct','triple',.30),('movement_30pct','path',.30)]
records=[];paths=[]
for i,(name,kind,rho) in enumerate(scenarios):
 old=[x for x in prior['records'] if x['scenario']==name]
 assert len(old)==20
 for x in old:
  hh,oracle=generate(kind,rho,x['seed'])
  assert crossing(np.cumsum(oracle))==x['oracle_crossing_delay']
  p=e_path(hh);records.append({'set':'replay','scenario':name,'seed':x['seed'],'crossing_delay':crossing(p),'old_v532_delay':x['blind_crossing_delay'],'max_log_e':float(max(0,p.max()))});paths.append(p)
 for j in range(50):
  seed=533000+100*i+j
  p=e_path(new_history(kind,rho,seed));records.append({'set':'independent_synthetic','scenario':name,'seed':seed,'crossing_delay':crossing(p),'max_log_e':float(max(0,p.max()))});paths.append(p)
 print(name,'replay',sum(x['scenario']==name and x['set']=='replay' and x['crossing_delay'] is not None for x in records),'new',sum(x['scenario']==name and x['set']=='independent_synthetic' and x['crossing_delay'] is not None for x in records),flush=True)
summary={}
for name,kind,rho in scenarios:
 summary[name]={'kind':kind,'rho':rho}
 for s in ['replay','independent_synthetic']:
  rs=[r for r in records if r['scenario']==name and r['set']==s];ds=[r['crossing_delay'] for r in rs if r['crossing_delay'] is not None]
  v={'histories':len(rs),'detections':len(ds),'rate':len(ds)/len(rs),'wilson95':wilson(len(ds),len(rs)),'median_delay_detected_only':float(np.median(ds)) if ds else None,'median_max_log_e':float(np.median([r['max_log_e'] for r in rs]))}
  if s=='replay':
   old=[r['old_v532_delay'] for r in rs if r['old_v532_delay'] is not None]
   v.update(v532_detections=len(old),v532_median_delay=float(np.median(old)) if old else None)
  summary[name][s]=v
result={'version':'V5.33','scope':'predeclared uniform prior across all triples for synthetic sensitivity; no real bias claim or forecasts; real historical path reused as descriptive audit','input_sha256':{n:sha(n) for n in ['history_1254.csv','movement625.py','controlled_power_V5_32.py','result_V5_32.json']},'all_triples':K,'strength_grid':strength.tolist(),'uniform_prior':uniform_prior,'threshold_e':threshold,'replayed_histories':100,'new_independent_synthetic_histories':250,'total_synthetic_draws':len(records)*end,'test_range':[701,1254],'summary':summary,'historical_descriptive':{'crossing_delay':crossing(actual),'max_e':float(np.exp(max(0,actual.max()))),'final_e':float(np.exp(actual[-1]))},'normalization':'all toy conditional expert likelihood ratios sum to one; arbitrary posterior mixture expectation one; exact histogram vs full array checks on real data','causality_targets':[901,1001,1101,1254],'limitations':'Artificial triplet alternatives deliberately favor a detector tailored to triplets; replay used for comparison only. New synthetic histories not new real observations. 50 histories per condition limited precision, no inference about actual draw bias. Threshold 20 has theoretical anytime false-alarm bound 5% only when test is fixed before a fair independent evaluation.','records':records,'elapsed_seconds':round(time.monotonic()-t0,2)}
(P/'result_V5_33.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'evidence_paths_V5_33.npz',log_e_paths=np.stack(paths),real_log_e_path=actual,sets=np.array([r['set'] for r in records]),scenarios=np.array([r['scenario'] for r in records]),seeds=np.array([r['seed'] for r in records]))
print(json.dumps({'summary':summary,'historical':result['historical_descriptive'],'elapsed_seconds':result['elapsed_seconds']},indent=2))
