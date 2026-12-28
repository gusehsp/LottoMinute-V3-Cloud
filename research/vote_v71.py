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
import ast,collections
D=dict(rows);N=math.comb(45,6)
inputs=['backtest60.csv']+[f'rounds_v6{i}.csv' for i in range(1,10)]
M=collections.defaultdict(lambda:collections.defaultdict(list))
byround=collections.defaultdict(lambda:collections.defaultdict(list))
for i,f in enumerate(inputs):
 for r in csv.DictReader(open(f)):
  t=int(r['round']);assert 701<=t<=1256
  key=f'6.{i}/'+next((r[k] for k in ['strategy','model','depth'] if k in r),'single' if i<2 else 'selected' if i==4 else 'graph')
  if i<3:
   tickets=[[int(r['n'+str(j)]) for j in range(1,7)]]
   h=[int(r['hits'])];b=[int(r['bonus'])]
  else:
   tickets=ast.literal_eval(r.get('tickets',r.get('selected')))
   h=ast.literal_eval(r['hits']);b=ast.literal_eval(r['bonus'])
  assert len(tickets)==len(h)==len(b)
  for a,z,c in zip(tickets,h,b):
   u=tuple(sorted(a));assert len(u)==len(set(u))==6 and 1<=min(u)<=max(u)<=45
   assert len(set(a)&set(D[t][:6]))==z and int(D[t][-1] in a)==c
   M[key][t].append((u,z,c));byround[t][u].append(key)
# Uniform baseline versus probability proportional to product of six number weights.
def elementary(w):
 p=np.zeros((len(w),7));p[:,0]=1
 for x in w.T:p[:,1:]+=p[:,:6]*x[:,None]
 return p
def prob(w):
 e=elementary(w);a=np.ones_like(w)
 for k in range(1,6):a=e[:,k,None]-w*a
 return w*a/e[:,6,None],e[:,6]
def votes(pools):
 u=np.unique(pools,axis=0)
 return np.stack([u.mean(0),pools.mean(0)]),len(u)
keys=[k for k in M if min(M[k])==701 and len(M[k][701])==5]
ts=np.arange(701,1257);n=len(ts)
pools=np.zeros((n,len(keys),45),int)
Y=np.zeros((n,45),int);B=Y.copy()
for i,t in enumerate(ts):
 Y[i,np.array(D[t][:6])-1]=1;B[i,D[t][6]-1]=1
 for j,k in enumerate(keys):pools[i,j,np.array([a for a,z,c in M[k][t]])-1]=1
assert (pools.sum(2)==30).all()
V,U=zip(*(votes(a) for a in pools));V=np.stack(V)
np.testing.assert_allclose(V[:,0],np.array([votes(np.vstack([a,a[:1]]))[0][0] for a in pools]))
rng=np.random.default_rng(71000);ties=rng.random((n,45))
seeds=list(range(71001,71005))
control=np.concatenate([np.random.default_rng(s).hypergeometric(30,15,6,(2500,n)).sum(1)/2780 for s in seeds])
dist=np.array([1.])
for _ in ts:dist=np.convolve(dist,hypergeom.pmf(np.arange(7),45,6,30))
result=dict(scope='reused retrospective 701-1256',version='V7.1',keys=keys,unique_range=[min(U),max(U)],unique_mean=np.mean(U),seeds=seeds,control95=np.percentile(control,[2.5,97.5]).tolist(),models={})
with open('rounds_v71.csv','w') as f:
 writer=csv.writer(f);writer.writerow(['round','mode','distinct_pools','tickets','hits','bonus','log_ratio','votes_1_to_45'])
 for j,name in enumerate(['distinct','raw']):
  v=V[:,j];w=2**v
  q,Z=prob(w)
  assert np.allclose(q.sum(1),6) and q.min()>0 and q.max()<1
  lr=np.log(N/Z)+(np.log(w)*Y).sum(1)
  ix=np.lexsort((ties,-v),axis=1)[:,:30].reshape(n,5,6)
  h=Y[np.arange(n)[:,None,None],ix].sum(2);b=B[np.arange(n)[:,None,None],ix].sum(2)
  assert all(len(set(a.flatten()))==30 for a in ix)
  for r,t in enumerate(ts):writer.writerow([t,name,U[r],(ix[r]+1).tolist(),h[r].tolist(),b[r].tolist(),lr[r],v[r].tolist()])
  counts=[int((h>=k).any(1).sum()) for k in [4,5]]+[int(((h==5)&(b==1)).any(1).sum())]
  ps=[dist[h.sum():].sum()]+[binom.sf(c-1,n,p) for c,p in zip(counts,[5*hypergeom.sf(3,45,6,6),5*235/N,30/N])]
  # Conditional expected hit sum for random resolution of the rank 30 tie.
  threshold=np.sort(v,axis=1)[:,-30,None];equal=v==threshold;above=v>threshold
  expectation=((above*Y).sum(1)+(30-above.sum(1))*(equal*Y).sum(1)/equal.sum(1)).sum()/2780
  result['models'][name]=dict(mean=h.mean(),tie_mean=expectation,counts=counts,hist=np.bincount(h.ravel(),minlength=7).tolist(),p=ps,adjusted156=np.minimum(1,156*np.array(ps)).tolist(),log_ratio=lr.sum(),log_blocks=lr.reshape(4,-1).sum(1).tolist(),brier=((q-Y)**2).mean(),blocks=h.reshape(4,-1).mean(1).tolist())
v=V[:,0]
result['groups']={}
for label,mask in [('none',v==0),('low',(v>0)&(v<.5)),('high',(v>=.5)&(v<1)),('all',v==1)]:
 a=int(mask.sum());c=int((mask*Y).sum())
 result['groups'][label]=[a,c,c/a if a else None]
assert sum(v[1] for v in result['groups'].values())==3336
# Frozen-list null for the four descriptive groups; not a prospective test.
result['group_check']={}
for name,mask in [('none',v==0),('low',(v>0)&(v<.5)),('high',(v>=.5)&(v<1)),('all',v==1)]:
 d=np.array([1.])
 for size in mask.sum(1):d=np.convolve(d,hypergeom.pmf(np.arange(7),45,int(size),6))
 assert abs(d.sum()-1)<1e-9
 count,obs,_=result['groups'][name]
 p=min(1.,2*min(d[:obs+1].sum(),d[obs:].sum()))
 result['group_check'][name]=dict(null95=(np.searchsorted(d.cumsum(),[.025,.975])/count).tolist(),two_tail=p,adj160=min(1,160*p))
for entry in result['models'].values():entry['adj160']=np.minimum(1,160*np.array(entry['p'])).tolist()
ref=pools[:,keys.index('6.5/equal3125')]
result['same_pool_as_5step']={}
for j,name in enumerate(['distinct','raw']):
 z=np.lexsort((ties,-V[:,j]),axis=1)[:,:30]
 result['same_pool_as_5step'][name]=int((ref[np.arange(n)[:,None],z].sum(1)==30).sum())
print(result['group_check'],result['same_pool_as_5step'])
result['sha256']={f:sha(f) for f in files+inputs+['vote_v71.py','rounds_v71.csv','round_1257.json']}
Path('result_V7_1.json').write_text(json.dumps(result,indent=2)+chr(10))
