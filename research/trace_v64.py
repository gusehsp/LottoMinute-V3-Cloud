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
import ast
ref=list(csv.DictReader(open('rounds_v63.csv')))
ref=[r for r in ref if r['model']=='paths']
assert len(ref)==556
T=np.array([ast.literal_eval(r['tickets']) for r in ref])-1
assert all(len(set(t.flatten()))==30 for t in T)
D=np.arange(700,1256)
def score(t,ix):
 return y[t,ix].sum(-1),b[t,ix].sum(-1)
h,bo=score(D[:,None,None],T)
for k,r in enumerate(ref):
 assert int(r['round'])==701+k and h[k].tolist()==ast.literal_eval(r['hits']) and bo[k].tolist()==ast.literal_eval(r['bonus'])
def pathmatrix(t):
 src=np.r_[np.flatnonzero(y[t-1]),b[t-1].argmax()]
 dest=end[:,src]
 return .85*lookup[dest[:,:6]].mean(1)+.15*lookup[dest[:,6]],dest
# 0.85/6 = 17/120 and 0.15 = 18/120. Invalid moves add an equal constant.
def exact(d):
 eye=np.vstack([np.eye(45,dtype=int),np.zeros((1,45),int)])
 return 17*eye[d[:,:6]].sum(1)+18*eye[d[:,6]]
def rank(q):
 return np.argsort(-q.round(12),axis=-1,kind='stable')[...,:30].reshape(q.shape[:-1]+(5,6))
trace=[];events=[];masks=[]
for i,j in np.argwhere(h>=4):
 t=i+700
 A,dest=pathmatrix(t)
 target=T[i,j];hit=target[y[t,target]==1]
 touch=np.isin(dest,hit).any(1)
 masks.append(touch)
 E=exact(dest)
 raw=np.argsort(-A.mean(0),kind="stable")[:30].reshape(5,6)
 assert set(raw[j])==set(target)
 fixed=rank(E.sum(0))[j]
 baseline=int(y[t,fixed].sum())
 minus=rank(E.sum(0)-E)
 match=y[t,minus].sum(2)
 changed=(match[:,j]<baseline)
 events.append(dict(draw=int(t+1),slot=int(j+1),ticket=(target+1).tolist(),matches=(hit+1).tolist(),bonus=int(b[t].argmax()+1),bonus_present=int(bo[i,j]),touch=int(touch.sum()),lower_after_removal=int(changed.sum()),higher_after_removal=int((match[:,j]>baseline).sum()),fixed_ticket=(fixed+1).tolist(),fixed_hits=baseline))
 assert set(fixed)==set(rank(A.mean(0))[j])
 if t==912:
  keep=touch.copy()
  for k in range(625):
   trace.append([k+1,str(moves[k]),int(touch[k]),*[(dest[k]==x).sum() for x in target],int(match[k,j]),int(match[k].max())])
  direct=[int((dest==x).sum()) for x in target]
  with open('paths913_v64.csv','w') as f:
   writer=csv.writer(f);writer.writerow(['path','moves','touch']+['to_'+str(x+1) for x in target]+['slot5_hits_without','max_hits_without']);writer.writerows(trace)
assert len(keep)==625 and h[212,4]==5
# Freeze the subset at the end of 913. Apply only to subsequent historical draws.
def forecast(a,c,mask):
 kernel=np.vstack([np.eye(45,dtype=int),np.zeros((1,45),int)])[end[mask]].sum(0)
 return rank((17*a+18*c)@kernel)
s=np.arange(913,1256);n=len(s)
picks=forecast(y[s-1],b[s-1],keep)
assert all(len(set(x.flatten()))==30 for x in picks)
for k in [0,110,342]:
 np.testing.assert_array_equal(picks[k],rank(pathmatrix(s[k])[0][keep].mean(0)))
allp=forecast(y[s-1],b[s-1],np.ones(625,bool))
pm=hypergeom.pmf(np.arange(7),45,6,30)
dist=np.array([1.])
for _ in s:dist=np.convolve(dist,pm)
def evaluate(t):
 z,c=score(s[:,None,None],t);total=int(z.sum())
 counts=[int((z>=5).any(1).sum()),int(((z==5)&(c==1)).any(1).sum())]
 ps=[float(dist[total:].sum())]+[float(binom.sf(k-1,n,5*m/math.comb(45,6))) for k,m in zip(counts,[235,6])]
 return dict(total=total,mean=float(z.mean()),hist=np.bincount(z.ravel(),minlength=7).tolist(),five_plus=counts[0],second=counts[1],p=ps,blocks=[float(a.mean()) for a in np.array_split(z,3)])
out=dict(version='V6.4',scope='retrospective only',events=events,direct_counts_913=direct,shared_touch=int(np.all(masks,axis=0).sum()),all_second=int(((h==5)&(bo==1)).sum()),all_4bonus=int(((h==4)&(bo==1)).sum()),post=[914,1256],selected=evaluate(picks),all_same_rounding=evaluate(allp),original=evaluate(T[213:]),rounding_diff=int((np.sort(allp,axis=2)!=np.sort(T[213:],axis=2)).any((1,2)).sum()))
out['adjusted34']=np.minimum(1,np.array(out['selected']['p'])*34).tolist()
seeds=list(range(64001,64005))
null=np.concatenate([np.random.default_rng(seed).hypergeometric(30,15,6,(2500,n)).sum(1)/(5*n) for seed in seeds])
out.update(seeds=seeds,control95=np.percentile(null,[2.5,97.5]).tolist(),control_mean=float(null.mean()))
with open('rounds_v64.csv','w') as f:
 writer=csv.writer(f);writer.writerow(['round','selected','hits','bonus','full_hits'])
 for t,u,v in zip(s,picks,allp):
  z,c=score(t,u);writer.writerow([t+1,(u+1).tolist(),z.tolist(),c.tolist(),score(t,v)[0].tolist()])
diff=(score(s[:,None,None],picks)[0]-score(s[:,None,None],allp)[0]).sum(1)
out['paired_win_tie_loss']=[int((np.sign(diff)==j).sum()) for j in (1,0,-1)]
out['common_stable']=int(np.all(np.array(masks)[[e['fixed_hits']>=4 for e in events]],axis=0).sum())
print(out['common_stable'],out['paired_win_tie_loss'],[(e['draw'],e['fixed_hits'],e['lower_after_removal'],e['higher_after_removal']) for e in events],out['selected']['mean'],out['all_same_rounding']['mean'])
out['sha256']={f:sha(f) for f in files+['trace_v64.py','joint_V5_42.py','rounds_v63.csv','paths913_v64.csv','rounds_v64.csv','round_1257.json']}
Path('result_V6_4.json').write_text(json.dumps(out,indent=2)+chr(10))
