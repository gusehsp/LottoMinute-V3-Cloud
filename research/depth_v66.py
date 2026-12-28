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
source=17*y[t-1]+18*b[t-1]
past=list(csv.DictReader(open('rounds_v65.csv')))
pm=hypergeom.pmf(np.arange(7),45,6,30)
dist=np.array([1.])
for _ in t:dist=np.convolve(dist,pm)
R={};tickets=[];events=[]
def rank(z):return np.argsort(-z,axis=1,kind='stable')
def num(x):return (np.flatnonzero(x)+1).tolist()
with open('rounds_v66.csv','w') as f:
 wr=csv.writer(f);wr.writerow(['round','depth','tickets','hits','bonus','bonus_rank'])
 for d in range(1,8):
  dest=steps[:,dest].reshape(-1,45)
  if d<4:continue
  K=kernel(dest);assert len(dest)==5**d
  np.testing.assert_array_equal(K,np.linalg.matrix_power(A,d))
  scores=source@K
  order=rank(scores);ix=order[:,:30].reshape(n,5,6)
  if d<=5:
   prev=[ast.literal_eval(r['tickets']) for r in past if r['model']==('base625' if d==4 else 'equal3125')]
   np.testing.assert_array_equal(ix+1,prev)
  tickets.append(ix)
  h=y[t[:,None,None],ix].sum(2);bh=b[t[:,None,None],ix].sum(2)
  br=1+np.argmax(b[t[:,None],order],1)
  for i,s in enumerate(t):
   wr.writerow([s+1,d,(ix[i]+1).tolist(),h[i].tolist(),bh[i].tolist(),br[i]])
  for i,j in np.argwhere(h>=5):
   s=t[i];ticket=ix[i,j]
   pr=num(y[s-1]);hit=ticket[y[s,ticket]>0]
   gaps=[int(min(abs(int(a)//7-(p-1)//7)+abs(int(a)%7-(p-1)%7) for p in pr)) for a in hit]
   events.append(dict(draw=int(s+1),depth=d,slot=int(j+1),prior=pr,prior_bonus=num(b[s-1]),actual=num(y[s]),bonus=num(b[s]),bonus_rank=int(br[i]),ticket=(ticket+1).tolist(),matched=(hit+1).tolist(),distances=gaps,miss=(ticket[y[s,ticket]==0]+1).tolist(),second=bool(h[i,j]==5 and bh[i,j]),bonus_in_30=bool(br[i]<=30)))
  five=int((h>=5).any(1).sum());second=int(((h==5)&(bh==1)).any(1).sum())
  ps=[dist[h.sum():].sum(),binom.sf(five-1,n,5*235/N),binom.sf(second-1,n,5*6/N)]
  R[d]=dict(paths=len(dest),valid=int(K.sum()),mean=h.mean(),hist=np.bincount(h.ravel(),minlength=7).tolist(),second=second,four_bonus=int(((h==4)&(bh==1)).sum()),p=ps,adjusted70=np.minimum(1,70*np.array(ps)).tolist(),blocks=h.reshape(4,-1).mean(1).tolist())
# For each unique ticket swap one number out. The removed number is the only eligible bonus for second.
def union(group):
 unique={tuple(sorted(map(int,a))) for a in group}
 wins=set();seconds=set()
 bits=[1<<i for i in range(45)]
 for a in unique:
  m=sum(bits[i] for i in a);wins.add(m)
  for k in a:
   u=m^bits[k]
   for bit in bits:
    if not m&bit:
     v=u|bit;wins.add(v);seconds.add((v,k))
 return len(unique),len(wins),len(seconds)
assert union([range(6)]*2)==(1,235,234)
stats=np.array([union(group) for group in np.concatenate(tickets,axis=1)])
seeds=[66001,66002,66003,66004]
ctrl=np.concatenate([np.random.default_rng(seed).hypergeometric(30,15,6,(2500,n)).sum(1)/2780 for seed in seeds])
res=dict(version='V6.6',scope='701-1256 reused retrospective',models=R,events=events,control95=np.percentile(ctrl,[2.5,97.5]).tolist(),control_mean=ctrl.mean(),seeds=seeds,unique=int(stats[:,0].sum()),expected5_union=float(stats[:,1].sum()/N),expected2_union=float(stats[:,2].sum()/(N*39)),second_per_model=n*30/N,prob_zero_second_per_model=(1-30/N)**n)
# How common is the post-hoc pattern in these tickets?
coord=np.array([divmod(i,7) for i in range(45)])
near=(np.abs(coord[:,None]-coord[None,:]).sum(2)<=2)
close=(y[t-1]@near)>0
res['proximity']={}
for d,ix in enumerate(tickets,4):
 counts=close[t[:,None,None]-700,ix].sum(2)
 # Given exactly five matches, each of six exclusions is equiprobable.
 frac=(6*(counts==6)+(counts==5)).mean()/6
 res['proximity'][d]=dict(all_six=int((counts==6).sum()),conditional_fraction=float(frac),within_two=int(close.sum()),actual_within=int((close*y[t]).sum()),uniform_expected=float(close.sum()*6/45))
print(res['proximity'])
res['sha256']={f:sha(f) for f in files+['depth_v66.py','rounds_v65.csv','rounds_v66.csv','round_1257.json']}
Path('result_V6_6.json').write_text(json.dumps(res,indent=2)+chr(10))
