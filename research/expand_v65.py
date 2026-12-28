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
from collections import Counter
directions=[(0,0),(1,0),(-1,0),(0,1),(0,-1)]
eye=np.vstack([np.eye(45,dtype=int),np.zeros((1,45),int)])
def kernel(z):return eye[z].sum(0)
def tickets(score):return np.argsort(-score,axis=-1,kind='stable')[...,:30].reshape(*score.shape[:-1],5,6)
def sources(a,c):return 17*a+18*c
S=sources(y,b)
k4=kernel(end)
def select(a,c):
 active=np.ones(625,bool);events=[]
 for t in range(700,len(a)):
  ticket=tickets(sources(a[t-1],c[t-1])@k4)
  for ix in ticket[a[t,ticket].sum(1)>=4]:
   hit=ix[a[t,ix]>0]
   dest=end[:,np.flatnonzero(a[t-1]+c[t-1])]
   active &= np.isin(dest,hit).any(1)
   events.append(t+1)
 return active,events
mask,ev=select(y[:1090],b[:1090])
print(ev,mask.sum(),Counter(tuple(np.sum(moves[i],0)) for i in np.flatnonzero(mask)))
assert ev==[913,996,1090] and mask.sum()==20
assert all(tuple(np.sum(moves[i],0))==(0,1) for i in np.flatnonzero(mask))
steps=np.full((5,46),45)
for j,(dr,dc) in enumerate(directions):
 for x in range(45):
  r,c=divmod(x,7);r+=dr;c+=dc
  if 0<=r<7 and 0<=c<7 and 7*r+c<45:steps[j,x]=7*r+c
end5=steps[:,end].reshape(3125,45)
k5=kernel(end5)
mat=eye[steps[:,:45]]
np.testing.assert_array_equal(k5,np.linalg.matrix_power(mat.sum(0),5))
np.testing.assert_array_equal(k4,np.linalg.matrix_power(mat.sum(0),4))
with open('paths_v65.csv','w') as f:
 w=csv.writer(f);w.writerow(['id','moves','valid_starts'])
 for i in np.flatnonzero(mask):w.writerow([i+1,str(moves[i]),int((end[i]<45).sum())])
# Five direction weights, integer ratios 1..3. Remove proportional duplicates.
ratios=np.array([p for p in product([1,2,3],repeat=5) if math.gcd(*p)==1])
kernels=np.linalg.matrix_power(np.einsum('nd,dij->nij',ratios,mat),5)
den=ratios.sum(1)**5
def tune(a,c):
 src=sources(a[:-1],c[:-1])
 z=(src@kernels).astype(float)/(120*den[:,None,None])
 z+=(1-z.sum(2,keepdims=True))/45
 # One anchor then five uniform draws from remaining 44.
 loss=((5/44+39/44*z-a[None,1:])**2).sum(2)
 cs=np.c_[np.zeros(len(kernels)),loss.cumsum(1)]
 indices=np.arange(699,len(src))
 return (cs[:,indices]-cs[:,indices-200]).argmin(0)
choices=tune(y,b)
for stop in [701,1091,1256]:
 a=y[:stop].copy();c=b[:stop].copy()
 a[-1]=np.roll(a[-1],1);c[-1]=np.roll(c[-1],1)
 np.testing.assert_array_equal(tune(a,c),choices[:stop-700])
scores={'base625':S[699:-1]@k4,'equal3125':S[699:-1]@k5,
        'weighted3125':np.einsum('ti,tij->tj',S[699:-1],kernels[choices]),
        'common20':S[699:-1]@kernel(end[mask]),'right':S[699:-1]@mat[3]}
assert np.array_equal(scores['common20']>0,scores['right']>0)
print('same sets',np.array_equal(np.sort(tickets(scores['common20']).reshape(-1,30)),np.sort(tickets(scores['right']).reshape(-1,30))))
res=dict(version='V6.5',scope='reused historical only',selection=ev,net_move=[0,1],valid5=int((end5<45).sum()),weight_options=len(ratios),seeds=[65001,65002,65003,65004],windows={})
def hits(ix,t):return y[t[:,None,None],ix].sum(2),b[t[:,None,None],ix].sum(2)
with open('rounds_v65.csv','w') as f:
 writer=csv.writer(f);writer.writerow(['round','model','weights','tickets','hits','bonus','positive_candidates'])
 for start in (701,1091):
  t=np.arange(start-1,1256);n=len(t);o=start-701
  ctrl=np.concatenate([np.random.default_rng(seed+start).hypergeometric(30,15,6,(2500,n)).sum(1)/(5*n) for seed in res['seeds']])
  pm=hypergeom.pmf(np.arange(7),45,6,30);dist=np.array([1.])
  for _ in t:dist=np.convolve(dist,pm)
  out=dict(control95=np.percentile(ctrl,[2.5,97.5]).tolist(),control_mean=ctrl.mean(),models={})
  for name,raw in scores.items():
   sparse=name in ('common20','right')
   if start==701 and sparse:continue
   z=raw[o:];ix=tickets(z)
   assert all(len(set(r.flatten()))==30 for r in ix)
   h,bh=hits(ix,t)
   if start==701 or sparse:
    for l,r in enumerate(t):
     writer.writerow([r+1,name,ratios[choices[r-700]].tolist() if name=='weighted3125' else '',(ix[l]+1).tolist(),h[l].tolist(),bh[l].tolist(),int((z[l]>0).sum())])
   n5=int((h>=5).any(1).sum());n2=int(((h==5)&(bh==1)).sum())
   ps=[dist[h.sum():].sum(),binom.sf(n5-1,n,5*235/math.comb(45,6)),binom.sf(n2-1,n,5*6/math.comb(45,6))]
   info=dict(mean=h.mean(),hist=np.bincount(h.ravel(),minlength=7).tolist(),second=n2,p=ps,adjusted58=np.minimum(1,58*np.array(ps)).tolist(),positive=float((z>0).sum(1).mean()))
   if sparse:
    size=(z>0).sum(1);actual=((z>0)*y[t]).sum(1)
    # Expected mean over all random orders of the zero-score candidates.
    info.update(direct=int(actual.sum()),expected=float(size.sum()*6/45),tie_averaged=float((actual+(30-size)*(6-actual)/(45-size)).mean()/5))
    assert (size<30).all()
   out['models'][name]=info
   print(start,name,info['mean'],info['hist'],info.get('direct'),info.get('expected'),info.get('tie_averaged'),info['positive'])
  res['windows'][str(start)]=out
print(res['weight_options'],res['valid5'])
res['sha256']={f:sha(f) for f in files+['expand_v65.py','joint_V5_42.py','paths_v65.csv','rounds_v65.csv','round_1257.json']}
# Independent enumeration for round 1144, including tie sensitivity.
r=1143
check=np.zeros(45,int)
for start in np.flatnonzero(S[r-1]):
 for path in product(directions,repeat=5):
  u,v=divmod(start,7)
  for dr,dc in path:
   u+=dr;v+=dc
   if not (0<=u<7 and 0<=v<7 and 7*u+v<45):break
  else:check[7*u+v]+=S[r-1,start]
np.testing.assert_array_equal(check,scores['equal3125'][r-700])
ticket=tickets(check)[2]
event=dict(prior=rows[r-1],actual=rows[r],ticket=(ticket+1).tolist(),reverse=(45-tickets(check[::-1])[2]).tolist(),scores=check.tolist())
print(event)
res['event1144']=event
Path('result_V6_5.json').write_text(json.dumps(res,indent=2)+chr(10))
