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
P=6/45
from itertools import product,combinations
from joint_V5_42 import K
moves=list(product([(0,0),(1,0),(-1,0),(0,1),(0,-1)],repeat=4))
end=np.full((625,45),45)
for i,path in enumerate(moves):
 for x in range(45):
  r,c=divmod(x,7)
  for dr,dc in path:
   r+=dr;c+=dc
   if not(0<=r<7 and 0<=c<7 and r*7+c<45):break
  else:end[i,x]=r*7+c
assert (end<45).sum()==18305
lookup=np.vstack([np.eye(45),np.full(45,1/45)])
np.testing.assert_allclose(lookup[end].mean(0),K)
pairs=np.array(list(combinations(range(6),2)))
def shape(x):
 r,c=np.divmod(x,7)
 return np.bincount(7*abs(np.diff(r[pairs]).ravel())+abs(np.diff(c[pairs]).ravel()),minlength=49)
def evaluate(a,bonus):
 X=np.array([np.flatnonzero(row) for row in a]);B=bonus.argmax(1)
 shapes=np.array([shape(x) for x in X])
 errors=[];pred=[];masks=[]
 for t in range(600,len(a)):
  dest=end[:,np.r_[X[t-1],B[t-1]]]
  pathq=.85*lookup[dest[:,:6]].mean(1)+.15*lookup[dest[:,6]]
  dist=abs(shapes[:t-1]-shapes[t-1]).sum(1)
  cutoff=np.partition(dist,29)[29]
  similar=a[1:t][dist<=cutoff].mean(0)/6
  pool=np.vstack([pathq,similar])
  if t>=700:
   keep=np.sum(errors[-100:],0)>1e-10
   full=(pathq.mean(0)+similar)/2
   parts=[]
   if keep[:-1].any():parts.append(pathq[keep[:-1]].mean(0))
   if keep[-1]:parts.append(similar)
   filtered=np.mean(parts,0) if parts else np.full(45,1/45)
   pred.append([pathq.mean(0),similar,full,filtered]);masks.append(keep)
  errors.append(pool@a[t]-6/45)
 return np.array(pred),np.array(masks)
Q,M=evaluate(y,b)
for stop in [710,1001,1256]:
 a=y[:stop].copy();c=b[:stop].copy()
 a[-1]=np.roll(a[-1],1);c[-1]=np.roll(c[-1],1)
 v,m=evaluate(a,c)
 np.testing.assert_allclose(v,Q[:stop-700]);np.testing.assert_array_equal(m,M[:stop-700])
assert np.allclose(Q.sum(2),1) and Q.min()>=0
# Draw one anchor from q then five uniformly from remaining 44.
# 235 qualifying tickets. Each winning number occurs in 196, each other number in 6.
# 6 second-prize tickets. Each winning number occurs in 5, bonus in all 6.
mass=(Q*y[700:,None]).sum(2);bm=(Q*b[700:,None]).sum(2)
r5=(196*mass+6*(1-mass))*45/(235*6)
r2=(5*mass+6*bm)*45/36
assert np.isclose((196*6+6*39),235*6)
names=['paths','shape','combined','filtered']
ix=np.argsort(-Q,axis=2,kind='stable')[:,:,:30].reshape(556,4,5,6)
assert all(len(set(t.flatten()))==30 for t in ix.reshape(-1,5,6))
h=y[np.arange(700,1256)[:,None,None,None],ix].sum(3)
bh=b[np.arange(700,1256)[:,None,None,None],ix].sum(3)
pm=hypergeom.pmf(np.arange(7),45,6,30)
d=np.array([1.])
for _ in h:d=np.convolve(d,pm)
controls=np.concatenate([np.random.default_rng(i).hypergeometric(30,15,6,(2500,556)).sum(1)/2780 for i in range(63001,63005)])
res=dict(version='V6.3',scope='retrospective 701-1256',seeds=[63001,63002,63003,63004],control95=np.quantile(controls,[.025,.975]).tolist(),control_mean=controls.mean(),kept_paths=M[:,:625].sum(1).mean(),kept_shape=int(M[:,-1].sum()),models={})
with open('rounds_v63.csv','w') as f:
 writer=csv.writer(f);writer.writerow(['round','model','paths_kept','shape_kept','five_plus_ratio','second_ratio','tickets','hits','bonus'])
 for j,name in enumerate(names):
  z=h[:,j];z5=int((z>=5).any(1).sum())
  ps=[d[z.sum():].sum(),binom.sf(z5-1,556,5*235/math.comb(45,6))]
  res['models'][name]=dict(mean=z.mean(),total=int(z.sum()),hist=np.bincount(z.ravel(),minlength=7).tolist(),second=int(((z==5)&(bh[:,j]==1)).sum()),mean_ratio5=r5[:,j].mean(),mean_ratio2=r2[:,j].mean(),blocks=z.reshape(4,-1).mean(1).tolist(),p=ps,adjusted31=np.minimum(1,np.array(ps)*31).tolist())
  for i in range(556):writer.writerow([701+i,name,int(M[i,:625].sum()),int(M[i,-1]),r5[i,j],r2[i,j],(ix[i,j]+1).tolist(),z[i].tolist(),bh[i,j].tolist()])
res['sha256']={f:sha(f) for f in files+['grid_v63.py','joint_V5_42.py','round_1257.json','rounds_v63.csv']}
# Independent path recomputation for the historical five-hit event.
events=[]
for i,j,k in np.argwhere(h>=5):
 t=int(i+700)
 assert j==0
 weights=.85*K[np.flatnonzero(y[t-1])].mean(0)+.15*K[b[t-1].argmax()]
 np.testing.assert_allclose(Q[i,j],weights)
 rank=np.argsort(-weights,kind='stable')
 ticket=ix[i,j,k]
 def numbers(a):return (np.flatnonzero(a)+1).tolist()
 event=dict(round=t+1,model=names[j],slot=int(k+1),ticket=sorted((ticket+1).tolist()),actual=numbers(y[t]),bonus=numbers(b[t])[0],prior=numbers(y[t-1]),prior_bonus=numbers(b[t-1])[0],direct_kernel_ticket=sorted((rank[6*k:6*k+6]+1).tolist()))
 events.append(event)
print(events)
robust={}
for digits in (10,12,14):
 for reverse in (False,True):
  q0=np.round(Q[:,0],digits)
  ix0=44-np.argsort(-q0[:,::-1],kind='stable') if reverse else np.argsort(-q0,kind='stable')
  ix0=ix0[:,:30].reshape(-1,5,6)
  s=y[np.arange(700,1256)[:,None,None],ix0].sum(2)
  robust[str((digits,reverse))]=[int(s.sum()),(np.where((s>=5).any(1))[0]+701).tolist(),sorted((ix0[212,4]+1).tolist())]
res['events']=events
res['tie_sensitivity']=robust
print(robust)
Path('result_V6_3.json').write_text(json.dumps(res,indent=2)+chr(10))
