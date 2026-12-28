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
seeds=[68001,68002,68003,68004]
g=np.repeat(np.arange(5),6)
u,v=np.where(np.triu(g[:,None]!=g[None,:],1))
assert len(u)==360
def optimize(W,starts):
 # Simultaneous steepest ascent over cross-ticket swaps for each start.
 p=starts.copy();r=np.arange(len(p))
 def obj(ix):
  a=ix.reshape(-1,5,6)
  return W[a[:,:,:,None],a[:,:,None,:]].sum((1,2,3))//2
 init=obj(p);delta=np.zeros_like(init)
 for step in range(150):
  z=W[p[:,:,None],p[:,None,:]]
  sums=z.reshape(len(p),30,5,6).sum(3)
  gain=sums[:,u,g[v]]+sums[:,v,g[u]]-sums[:,u,g[u]]-sums[:,v,g[v]]-2*z[:,u,v]
  k=gain.argmax(1);best=gain[r,k]
  if best.max()<=0:break
  a=u[k];b=np.where(best>0,v[k],a)
  p[r,a],p[r,b]=p[r,b].copy(),p[r,a].copy()
  delta+=best.clip(min=0)
 else:raise RuntimeError('not converged')
 final=obj(p);np.testing.assert_array_equal(final,init+delta)
 j=final.argmax()
 return p[j],int(final[j]-init[0])
def run(a,c,i):
 pool=np.argsort(-((17*a[i-1]+18*c[i-1])@K),kind='stable')[:30]
 X=a[:i,pool];W=X.T@X;np.fill_diagonal(W,0)
 starts=np.stack([np.arange(30)]+[np.random.default_rng([s,i]).permutation(30) for s in seeds])
 plus,up=optimize(W,starts);minus,down=optimize(-W,starts)
 return pool[np.array([starts[0],plus,minus])].reshape(3,5,6),[up,down]
pred,gains=zip(*(run(y,b,i) for i in t))
ix=np.stack(pred)
for i in [700,912,1143,1255]:
 a=y[:i+1].copy();c=b[:i+1].copy()
 a[i]=np.roll(a[i],1);c[i]=np.roll(c[i],1)
 np.testing.assert_array_equal(ix[i-700],run(a,c,i)[0])
ref=[ast.literal_eval(r['tickets']) for r in csv.DictReader(open('rounds_v67.csv')) if r['model']=='base']
np.testing.assert_array_equal(ix[:,0]+1,ref)
pools=np.sort(ix.reshape(n,3,30),2)
assert (pools==pools[:,0:1]).all() and (np.diff(pools,axis=2)>0).all()
h=y[t[:,None,None,None],ix].sum(3);bh=b[t[:,None,None,None],ix].sum(3)
m=h[:,0].sum(1);bonus=bh[:,0].sum(1)
assert (h.sum(2)==m[:,None]).all() and (bh.sum(2)==bonus[:,None]).all()
def distribution(p):
 d=np.array([1.])
 for x in p:d=np.convolve(d,[1-x,x])
 assert abs(d.sum()-1)<1e-10
 return d
probs=[5*hypergeom.sf(k-1,30,m,6) for k in (4,5)]+[bonus*np.array([math.comb(int(k),5) for k in m])/math.comb(29,5)]
null=[distribution(p) for p in probs]
sim=np.concatenate([(np.random.default_rng(s+100).random((2500,n))<probs[0]).sum(1) for s in seeds])
result=dict(version='V6.8',scope='retrospective 701-1256',seeds=seeds,mean_swap_objective_changes=np.mean(gains,0).tolist(),
 random_expected=[float(p.sum()) for p in probs],random95=np.searchsorted(null[0].cumsum(),[.025,.975]).tolist(),simulated4_mean=sim.mean(),models={})
with open('rounds_v68.csv','w') as f:
 writer=csv.writer(f);writer.writerow(['round','strategy','tickets','hits','bonus','pair_count_change'])
 for j,name in enumerate(['base','together','apart']):
  z=h[:,j];c=bh[:,j];four=(z>=4).any(1)
  counts=[int(four.sum()),int((z>=5).any(1).sum()),int(((z==5)&(c==1)).any(1).sum())]
  ps=[min(1.,d[k:].sum()) for k,d in zip(counts,null)]
  result['models'][name]=dict(mean=z.mean(),hist=np.bincount(z.ravel(),minlength=7).tolist(),counts=counts,draws4=(t[four]+1).tolist(),blocks4=four.reshape(4,-1).sum(1).tolist(),four_bonus=int(((z==4)&(c==1)).sum()),p=ps,adjusted108=np.minimum(1,108*np.array(ps)).tolist())
  for k,i in enumerate(t):
   writer.writerow([i+1,name,(ix[k,j]+1).tolist(),z[k].tolist(),c[k].tolist(),[0,gains[k][0],-gains[k][1]][j]])
# Pair co-occurrence residual test on the full 45 numbers.
# Remove additive number effects. Under uniform draws, a zero-row-sum pair
# matrix has score variance (p2-2*p3+p4) times its upper triangle squared norm.
def center(W):
 W=W.astype(float);np.fill_diagonal(W,0)
 a=(W.sum(1)-W.sum()/88)/43
 W-=a[:,None]+a[None,:];np.fill_diagonal(W,0)
 assert abs(W.sum(1)).max()<1e-9
 return W
from itertools import combinations
left,right=np.array(list(combinations(range(6),2))).T
pr=[math.comb(6,k)/math.comb(45,k) for k in [2,3,4]]
factor=pr[0]-2*pr[1]+pr[2]
def pairseries(a):
 W=a[:700].T@a[:700];values=[]
 for row in a[700:]:
  C=center(W);s=np.flatnonzero(row)
  values.append(C[s[left],s[right]].sum()/np.sqrt((C*C).sum()/2*factor))
  W+=np.outer(row,row)
 return np.array(values)
z=pairseries(y)
# Fresh uniform histories: sample the first six positions by partial Fisher-Yates.
# The same expanding history is shared within each simulated trajectory.
def simulate(seed,k=256):
 rng=np.random.default_rng(seed)
 W=np.zeros((k,45,45),np.int32);freq=np.zeros((k,45),np.int32)
 total=np.zeros(k);idx=np.arange(k)[:,None];r=np.arange(k)
 norm=np.zeros(k)
 for i in range(1256):
  deck=np.tile(np.arange(45),(k,1))
  for j in range(6):
   pos=rng.integers(j,45,k)
   deck[r,j],deck[r,pos]=deck[r,pos].copy(),deck[r,j].copy()
  s=deck[:,:6];x=np.minimum(s[:,left],s[:,right]);q=np.maximum(s[:,left],s[:,right])
  raw=W[idx,x,q].sum(1)
  if i>=700:
   a=(5*freq-15*i/44)/43
   sq=norm-(a*5*freq).sum(1)
   total+=(raw-5*a[idx,s].sum(1))/np.sqrt(factor*sq)
  norm+=2*raw+15
  W[idx,x,q]+=1;freq[idx,s]+=1
 return total/n
simz=np.concatenate([simulate(s+200) for s in seeds])
pv=(1+int((np.abs(simz)>=abs(z.mean())).sum()))/(1+len(simz))
result['pair_test']=dict(observed=z.mean(),blocks=z.reshape(4,-1).mean(1).tolist(),N=len(simz),null95=np.percentile(simz,[2.5,97.5]).tolist(),p=pv,adjusted109=min(1,109*pv))
print(result['pair_test'])
for obj in result['models'].values():obj['adjusted109']=np.minimum(1,109*np.array(obj['p'])).tolist()
result['sha256']={f:sha(f) for f in files+['pair_v68.py','rounds_v67.csv','rounds_v68.csv','round_1257.json']}
Path('result_V6_8.json').write_text(json.dumps(result,indent=2)+chr(10))
