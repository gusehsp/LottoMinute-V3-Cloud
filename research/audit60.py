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
def features(y,b):
 c=y.sum(0);d=b.sum(0)
 return np.array([c@c,d@d,(y[1:]*y[:-1]).sum(),(y[2:]*y[:-2]).sum(),
 (y[1:]*b[:-1]).sum(),(b[1:]*y[:-1]).sum(),(b[1:]*b[:-1]).sum(),
 (y[:,1:]*y[:,:-1]).sum(),((y@np.arange(1,46)-138)**2).sum(),y[:628].sum(0)@y[628:].sum(0)])
def replay(i):
 state=(i+6000000)<<32; mask=(1<<64)-1; draws=[]
 for _ in range(1256):
  draw=[]
  while len(draw)<7:
   state=(state+0x9e3779b97f4a7c15)&mask
   z=((state^(state>>30))*0xbf58476d1ce4e5b9)&mask
   z=((z^(z>>27))*0x94d049bb133111eb)&mask
   v=((z^(z>>31))>>32)*45
   if v%2**32>=2**32%45 and 1+(v>>32) not in draw:draw.append(1+(v>>32))
  draws.append(draw)
 return features(*encode(draws))
raw='/tmp/features60.bin'
sim=np.fromfile(raw,dtype='<i4').reshape(1000000,10)
for i in [0,99999,100000,999999]:np.testing.assert_array_equal(replay(i),sim[i])
y,b=encode([x for _,x in rows])
obs=features(y,b)
forest=IsolationForest(n_estimators=100,max_samples=512,random_state=60001,n_jobs=4).fit(sim[:100000])
scores=-forest.score_samples(np.vstack([obs,sim[100000:]]))
p=float((1+(scores[1:]>=scores[0]).sum())/len(scores))
tails=np.minimum(1,2*(1+np.minimum((sim<=obs).sum(0),(sim>=obs).sum(0)))/1000001)
names=['main_ss','bonus_ss','lag1','lag2','bonus_to_main','main_to_bonus','bonus_repeat','adjacent','sum_ss','half_product']
report=dict(version='V6.0',scope='retrospective only',N=1000000,train=100000,calibration=900000,anomaly_p=p,
 features={n:[int(o),float(m),float(t)] for n,o,m,t in zip(names,obs,sim.mean(0),tails)},
 numpy=np.__version__,sklearn=sklearn.__version__,sha256={f:sha(f) for f in files+['audit60.py','null60.cpp',raw,'round_1257.json']})
# Each feature matrix is constructed from a truncated history.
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
   out.append([t+1,*list(ix+1),int(y[t,ix].sum()),int(b[t,ix].sum()),np.mean((q-y[t])**2)])
 return np.array(out)
r=backtest(y,b)
np.testing.assert_allclose(r[:102],backtest(y[:802],b[:802]))
np.savetxt('backtest60.csv',r,delimiter=',',header='round,n1,n2,n3,n4,n5,n6,hits,bonus,brier',comments='',fmt=['%d']*9+['%.12f'])
hits=r[:,7].astype(int);n=len(hits)
pm=hypergeom.pmf(np.arange(7),45,6,6);dist=np.array([1.])
for _ in hits:dist=np.convolve(dist,pm)
assert abs(dist.sum()-1)<1e-10
ph=float(dist[hits.sum():].sum())
report.update(rounds=[701,1256],hits=int(hits.sum()),mean=float(hits.mean()),hist=np.bincount(hits,minlength=7).tolist(),
 second=int(((hits==5)&(r[:,8]==1)).sum()),blocks=[float(x.mean()) for x in np.array_split(hits,4)],
 brier=float(r[:,9].mean()),uniform_brier=6/45*(1-6/45),upper_p=ph,
 null95_mean=(np.searchsorted(dist.cumsum(),[.025,.975])/n).tolist(),
 bonferroni_12=np.minimum(1,np.r_[p,ph,tails]*12).tolist())
# Follow-up chosen after inspecting the half-product. Descriptive only.
follow={}
for name,direction in [('cold',1),('hot',-1)]:
 h=np.array([y[t,np.argsort(direction*y[t-100:t].sum(0),kind='stable')[:6]].sum() for t in range(700,1256)])
 follow[name]=dict(total=int(h.sum()),mean=float(h.mean()),blocks=[int(a.sum()) for a in np.array_split(h,4)],upper_p=float(dist[h.sum():].sum()))
report['posthoc']=follow
report['bonferroni_14']=np.minimum(1,np.r_[p,ph,tails,follow['cold']['upper_p'],follow['hot']['upper_p']]*14).tolist()
print(follow)
Path('result_V6_0.json').write_text(json.dumps(report,indent=2)+chr(10))
