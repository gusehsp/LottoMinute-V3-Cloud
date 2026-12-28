import numpy as np, csv, json, hashlib, math, sklearn
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from scipy.stats import hypergeom
from scipy.optimize import brentq
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
reg=json.loads(Path('round_1257.json').read_text())
files=['history_1254.csv','verified_draw_1255.csv','verified_draw_1256.csv']
for f in files:assert sha(f)==reg['source_sha256'][f]
rows=sorted((int(r[0].replace(',','')),list(map(int,r[1:8] if f==files[0] else r[2:9]))) for f in files for r in list(csv.reader(open(f,encoding='utf-8-sig')))[1:] if r)
assert [i for i,x in rows]==list(range(1,1257))
assert all(len(set(x))==7 and min(x)>0 and max(x)<=45 for i,x in rows)
def encode(nums):
 e=np.eye(45,dtype=int)[np.array(nums)-1]
 return e[:,:6].sum(1),e[:,6]
y,b=encode([x for _,x in rows])
def inputs(h,bh):
 a,c=h[-1],h[-2]
 near=np.r_[0,a[:-1]]+np.r_[a[1:],0]
 # earlier transitions from each of the six last main numbers to each candidate
 trans=(h[:-1]@a)@h[1:]
 return np.stack([a,c,bh[-1],bh[-2],a*c,bh[-1]*c,near,h[-25:].sum(0),h[-100:].sum(0),bh[-100:].sum(0),trans],1)
def backtest(y,b):
 X=np.stack([inputs(y[:i],b[:i]) for i in range(100,len(y))])
 out=[]
 for start in range(700,len(y),50):
  A=X[:start-100].reshape(-1,X.shape[2])
  mu=A.mean(0);sd=A.std(0).clip(.01)
  model=LogisticRegression(C=.001,max_iter=500).fit((A-mu)/sd,y[100:start].ravel())
  assert model.n_iter_[0]<500
  for t in range(start,min(start+50,len(y))):
   z=model.decision_function((X[t-100]-mu)/sd)
   q=expit(z+brentq(lambda v:expit(z+v).sum()-6,-100,100))
   ix=np.argsort(-q,kind='stable')[:6]
   out.append(q)
 return np.array(out)
from scipy.special import logit
from scipy.stats import binomtest
sim=np.fromfile('/tmp/blocks61.bin',dtype='<i4').reshape(100000,4,3)
def block(a,c):
 return [(a[2:]*a[:-2]).sum(),(c[1:]*c[:-1]).sum(),a[:157].sum(0)@a[157:].sum(0)]
obs=np.array([block(y[i:i+314],b[i:i+314]) for i in range(0,1256,314)])
mu=np.array([312*.8,313/45,157**2*.8])
assert np.max(abs(sim.mean(0)-mu)/sim.std(0))<.025
# Third strongest of four blocks: requires at least three blocks supporting the direction.
def recurrence(v):return np.sort((v-mu)*[1,1,-1],axis=-2)[...,1,:]
p=(1+(recurrence(sim)>=recurrence(obs)).sum(0))/100001
base=backtest(y,b)
np.testing.assert_allclose(base[:102],backtest(y[:802],b[:802]))
old=np.loadtxt('backtest60.csv',delimiter=',',skiprows=1)
np.testing.assert_array_equal(np.argsort(-base,axis=1,kind='stable')[:,:6]+1,old[:,1:7])
np.testing.assert_allclose(((base-y[700:])**2).mean(1),old[:,-1],atol=1e-11)
def correct(qs,a,c):
 # Ridge fit to all previous one-step errors. All three variables centered within each round.
 g=np.eye(3)*4500;rhs=np.zeros(3);out=[];scores=[]
 for t,q in enumerate(qs,700):
  z=np.stack([a[t-2],c[t-1],-a[t-157:t].sum(0)],1)
  z=(z-z.mean(0))/z.std(0).clip(.001)
  beta=np.linalg.solve(g,rhs)
  v=logit(q)+z@beta/(6/45*(1-6/45))
  pred=expit(v+brentq(lambda u:expit(v+u).sum()-6,-100,100))
  out.append(pred)
  err=z.T@(a[t]-q)
  scores.append(err)
  rhs+=err;g+=z.T@z
 return np.array(out),np.array(scores)
pred,e=correct(base,y,b)
np.testing.assert_allclose(pred[:300],correct(base[:300],y[:1000],b[:1000])[0])
assert np.allclose(pred.sum(1),6)
ix=np.argsort(-pred,axis=1,kind='stable')[:,:6]
hits=y[np.arange(700,1256)[:,None],ix].sum(1)
bonus=b[np.arange(700,1256)[:,None],ix].sum(1)
loss=((pred-y[700:])**2).mean(1)
delta=loss-((base-y[700:])**2).mean(1)
dist=np.array([1.])
for _ in hits:dist=np.convolve(dist,hypergeom.pmf(np.arange(7),45,6,6))
ph=dist[hits.sum():].sum()
br=int((b[700:]*b[699:-1]).sum())
pb=binomtest(br,len(hits),1/45,alternative='greater').pvalue
pv=np.r_[p,ph,pb]
np.savetxt('rounds_v61.csv',np.column_stack([old[:,0],ix+1,hits,bonus,loss,delta,e]),delimiter=',',header='round,n1,n2,n3,n4,n5,n6,hits,bonus,brier,delta,lag2_error,prior_bonus_error,cold_error',comments='',fmt=['%d']*9+['%.12g']*5)
result=dict(version='V6.1',scope='retrospective only',blocks=obs.tolist(),expected=mu.tolist(),support=(((obs-mu)*[1,1,-1]>0).sum(0)).tolist(),
 null_N=len(sim),seed_start=8100000,bonus_repeats=br,rounds=[701,1256],residual_means=e.mean(0).tolist(),
 hist=np.bincount(hits,minlength=7).tolist(),second=int(((hits==5)&(bonus==1)).sum()),total=int(hits.sum()),mean=float(hits.mean()),brier=float(loss.mean()),base_brier=float(old[:,-1].mean()),uniform_brier=6/45*39/45,
 delta_blocks=delta.reshape(4,-1).mean(1).tolist(),p_order=['lag2','bonus_repeat','half_product','main_hits','bonus_repeat_recent'],upper_p=pv.tolist(),adjusted5=np.minimum(1,pv*5).tolist(),adjusted19=np.minimum(1,pv*19).tolist(),
 sha256={f:sha(f) for f in files+['null60.cpp','replicate_v61.cpp','residual_v61.py','backtest60.csv','rounds_v61.csv','/tmp/blocks61.bin','round_1257.json']})
Path('result_V6_1.json').write_text(json.dumps(result,indent=2)+chr(10))
print({k:v for k,v in result.items() if k!='sha256'})
