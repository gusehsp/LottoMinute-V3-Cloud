import numpy as np, csv, json, hashlib, math
from scipy.stats import hypergeom,binom
from scipy.special import softmax
from pathlib import Path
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
import ast
steps=np.full((5,46),45,dtype=int)
for i,(dr,dc) in enumerate([(0,0),(1,0),(-1,0),(0,1),(0,-1)]):
 for x in range(45):
  r,c=divmod(x,7);r+=dr;c+=dc
  if 0<=r<7 and 0<=c<7 and 7*r+c<45:steps[i,x]=7*r+c
def kernel(dest):
 return np.array([np.bincount(col,minlength=46)[:45] for col in dest.T])
A=kernel(steps[:,:45])
dest=np.arange(45)[None,:]
t=np.arange(700,1256)
n=len(t);N=math.comb(45,6)
K=np.linalg.matrix_power(A,5)
windows=[10,30,50,100,200]
seeds=[69001,69002,69003,69004]
names=['base']+[f'{k}x{w}' for k in (3,4) for w in windows]+['adaptive']
C=np.array([[math.comb(i,k) for i in range(7)] for k in (3,4)])
def predict(a,c):
 out=[];weights=[];credit=np.zeros(11)
 for i in range(600,len(a)):
  pool=np.argsort(-((17*a[i-1]+18*c[i-1])@K),kind='stable')[:30]
  orders=np.vstack([pool]+[pool[np.random.default_rng([seed,i]).random((16,30)).argsort(1)] for seed in seeds])
  partitions=orders.reshape(-1,5,6)
  match=a[i-200:i][::-1,orders].reshape(200,65,5,6).sum(3)
  scores=C[:,match].sum(3).cumsum(1)[:,np.array(windows)-1].reshape(10,65)
  ids=np.r_[0,scores.argmax(1)]
  w=softmax(.25*credit)
  # Weighted vote over the normalized subset scores, with one baseline expert.
  normalized=scores/np.maximum(1,scores.max(1,keepdims=True))
  choice=np.argmax(w[1:]@normalized+w[0]*(np.arange(65)==0))
  picks=partitions[np.r_[ids,choice]]
  if i>=700:out.append(picks);weights.append(w)
  reward=a[i,picks[:-1]].sum(2).max(1)
  credit=.98*credit+reward-reward.mean()
 return np.array(out),np.array(weights)
ix,w=predict(y,b)
ref=[ast.literal_eval(r['tickets']) for r in csv.DictReader(open('rounds_v68.csv')) if r['strategy']=='base']
np.testing.assert_array_equal(ix[:,0]+1,ref)
for stop in [701,913,1256]:
 a=y[:stop].copy();c=b[:stop].copy()
 a[-1]=np.roll(a[-1],1);c[-1]=np.roll(c[-1],1)
 np.testing.assert_array_equal(predict(a,c)[0],ix[:stop-700])
pools=np.sort(ix.reshape(n,len(names),30),2)
assert (pools==pools[:,0:1]).all() and (np.diff(pools,axis=2)>0).all()
h=y[t[:,None,None,None],ix].sum(3);bh=b[t[:,None,None,None],ix].sum(3)
m=h[:,0].sum(1);bonus=bh[:,0].sum(1)
probs=[5*hypergeom.sf(k-1,30,m,6) for k in (4,5)]+[bonus*np.array([math.comb(int(k),5) for k in m])/math.comb(29,5)]
def dist(p):
 d=np.array([1.])
 for q in p:d=np.convolve(d,[1-q,q])
 return d/d.sum()
null=list(map(dist,probs))
res=dict(version='V6.9',scope='reused 701-1256',seeds=seeds,random_expected=[p.sum() for p in probs],random95=np.searchsorted(null[0].cumsum(),[.025,.975]).tolist(),mean_weight=w.mean(0).tolist(),models={})
with open('rounds_v69.csv','w') as f:
 wr=csv.writer(f);wr.writerow(['round','strategy','tickets','hits','bonus','expert_weight'])
 for j,name in enumerate(names):
  z=h[:,j];u=bh[:,j]
  counts=[int((z>=4).any(1).sum()),int((z>=5).any(1).sum()),int(((z==5)&(u==1)).sum())]
  ps=[min(1.,d[k:].sum()) for d,k in zip(null,counts)]
  res['models'][name]=dict(counts=counts,hist=np.bincount(z.ravel(),minlength=7).tolist(),p=ps,adjusted148=np.minimum(1,148*np.array(ps)).tolist(),changed=int((ix[:,j]!=ix[:,0]).any((1,2)).sum()),blocks4=(z>=4).reshape(4,-1).sum(1).tolist(),draws5=(t[(z>=5).any(1)]+1).tolist())
  print(name,counts,res['models'][name]['changed'],res['models'][name]['draws5'],ps[0])
  for k,r in enumerate(t):wr.writerow([r+1,name,(ix[k,j]+1).tolist(),z[k].tolist(),u[k].tolist(),w[k,j] if j<11 else ''])
# Missing for at least 10,20,30 consecutive draws. Simulate entire sequential gap histories.
lengths=np.array([10,20,30])
def simulate(seed):
 rng=np.random.default_rng(seed);r=np.arange(1024)
 age=np.zeros((1024,45),np.int16);total=np.zeros((1024,3));hits=total.copy()
 for i in range(670,1256):
  deck=np.tile(np.arange(45,dtype=np.int16),(1024,1))
  for j in range(6):
   pos=rng.integers(j,45,1024)
   deck[r,j],deck[r,pos]=deck[r,pos].copy(),deck[r,j].copy()
  pick=deck[:,:6]
  if i>=700:
   for j,k in enumerate(lengths):
    total[:,j]+=(age>=k).sum(1);hits[:,j]+=(age[r[:,None],pick]>=k).sum(1)
  age+=1;age[r[:,None],pick]=0
 return hits/total
sim=np.vstack([simulate(s+100) for s in seeds])
res['gaps']={}
for j,k in enumerate(lengths):
 mask=np.array([~a.any(0) for a in [y[i-k:i] for i in t]])
 opportunities=int(mask.sum());hit=int((mask*y[t]).sum());rate=hit/opportunities
 p=(1+int((sim[:,j]>=rate).sum()))/(1+len(sim))
 res['gaps'][str(k)]=dict(opportunities=opportunities,hits=hit,rate=rate,null95=np.percentile(sim[:,j],[2.5,97.5]).tolist(),upper_p=p,adjusted148=min(1,148*p))
print(res['gaps'])
res['sha256']={f:sha(f) for f in files+['window_v69.py','rounds_v68.csv','rounds_v69.csv','round_1257.json']}
Path('result_V6_9.json').write_text(json.dumps(res,indent=2)+chr(10))
