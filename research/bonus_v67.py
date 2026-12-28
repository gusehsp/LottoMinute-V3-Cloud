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
names=['base','regroup','replace','both']
def forecast(a,c):
 # Use only completed transitions. Bonus model blends frequency and conditional counts.
 m=np.argsort(-((17*a[-1]+18*c[-1])@K),kind='stable')
 weights=1+(a[:-1]@a[-1])+6*(c[:-1]@c[-1])
 qb=(weights@c[1:]+10)/(weights.sum()+450)
 ranked=np.argsort(-qb,kind='stable')
 add=ranked[~np.isin(ranked,m[:25])][:5]
 out=[]
 for tail in [m[25:30],add]:
  out.extend([np.r_[m[:25],tail].reshape(5,6),np.column_stack([m[:25].reshape(5,5),tail])])
 return np.array(out),ranked[:5],qb
allpred=[forecast(y[:i],b[:i]) for i in t]
ix,top,q=map(np.array,zip(*allpred))
assert np.allclose(q.sum(1),1)
assert np.all(np.diff(np.sort(ix.reshape(n,4,30),axis=2),axis=2)>0)
for i in [700,912,1143,1255]:
 a=y[:i+1].copy();c=b[:i+1].copy()
 a[i]=np.roll(a[i],1);c[i]=np.roll(c[i],1)
 for got,expected in zip(forecast(a[:-1],c[:-1]),allpred[i-700]):np.testing.assert_array_equal(got,expected)
past=[ast.literal_eval(r['tickets']) for r in csv.DictReader(open('rounds_v66.csv')) if r['depth']=='5']
np.testing.assert_array_equal(ix[:,0]+1,past)
h=y[t[:,None,None,None],ix].sum(3);bh=b[t[:,None,None,None],ix].sum(3)
for j in [0,2]:
 for v in [h,bh]:np.testing.assert_array_equal(v[:,j].sum(1),v[:,j+1].sum(1))
bt=int(b[t[:,None],top].sum())
dist=np.array([1.]);pm=hypergeom.pmf(np.arange(7),45,6,30)
for _ in t:dist=np.convolve(dist,pm)
# Exact matched null for total hits, plus simulated disjoint controls via random permutations of fixed roles.
seeds=[67001,67002,67003,67004]
def controls(seed):
 rng=np.random.default_rng(seed)
 main=rng.hypergeometric(30,15,6,(2500,n))
 bonus=rng.random(main.shape)<(30-main)/39
 return np.column_stack((main.mean(1)/5,bonus.sum(1)))
ctrl=np.concatenate([controls(seed) for seed in seeds])
res=dict(version='V6.7',scope='reused retrospective 701-1256',seeds=seeds,control95=np.percentile(ctrl,[2.5,97.5],axis=0).tolist(),bonus_top5=bt,bonus_p=binom.sf(bt-1,n,5/45),brier=((q-b[t])**2).sum(1).mean(),uniform_brier=44/45,models={})
for j,name in enumerate(names):
 z=h[:,j];u=bh[:,j]
 f=int((z>=5).any(1).sum());s=int(((z==5)&(u==1)).sum())
 ps=[dist[z.sum():].sum(),binom.sf(int(u.sum())-1,n,30/45),binom.sf(f-1,n,5*235/N),binom.sf(s-1,n,5*6/N)]
 opportunities=(z.sum(1)>=5)&(u.sum(1)==1)
 # Randomly repartition the same 30 numbers into five groups. Conditional on bonus, its five companions are uniform.
 expected=sum(math.comb(int(k),5) for k in z.sum(1)[opportunities])/math.comb(29,5)
 res['models'][name]=dict(total=int(z.sum()),mean=z.mean(),hist=np.bincount(z.ravel(),minlength=7).tolist(),bonus=int(u.sum()),four_bonus=int(((z==4)&(u==1)).sum()),second=s,eligible=int(opportunities.sum()),random_group_expected_second=expected,p=ps,adjusted87=np.minimum(1,87*np.array(ps)).tolist(),blocks=z.reshape(4,-1).mean(1).tolist())
res['top5_adj87']=min(1,87*res['bonus_p'])
res['changed_slots']=sum(5-len(set(a[0,4])&set(a[2,4])) for a in ix)
with open('rounds_v67.csv','w') as f:
 wr=csv.writer(f);wr.writerow(['round','model','bonus_top5','tickets','hits','bonus'])
 for k,i in enumerate(t):
  for j,name in enumerate(names):wr.writerow([i+1,name,(top[k]+1).tolist(),(ix[k,j]+1).tolist(),h[k,j].tolist(),bh[k,j].tolist()])
# Exact random partition benchmark conditional on these historical pools.
# At most one of five groups can reach four or more main hits.
for j,name in enumerate(names):
 z=h[:,j];u=bh[:,j]
 pool=z.sum(1)
 p4=5*hypergeom.sf(3,30,pool,6)
 p5=5*hypergeom.sf(4,30,pool,6)
 p2=np.array([math.comb(int(k),5)/math.comb(29,5) for k in pool])*u.sum(1)
 cond={}
 for typ,probs,observed in [('four_plus',p4,(z>=4).sum()),('five_plus',p5,(z>=5).sum()),('second',p2,((z==5)&(u==1)).sum())]:
  d=np.array([1.])
  for p in probs:d=np.convolve(d,[1-p,p])
  assert abs(d.sum()-1)<1e-10
  cond[typ]=[int(observed),probs.sum(),min(1.,d[observed:].sum())]
 res['models'][name]['partition']=cond
 res['models'][name]['adjusted99']=np.minimum(1,99*np.array(res['models'][name]['p']+[v[2] for v in cond.values()])).tolist()
 print(name,cond)
res['top5_adj99']=min(1,99*res['bonus_p'])
res['sha256']={f:sha(f) for f in files+['bonus_v67.py','rounds_v66.csv','rounds_v67.csv','round_1257.json']}
Path('result_V6_7.json').write_text(json.dumps(res,indent=2)+chr(10))
