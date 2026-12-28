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
def run(a):
    logw=np.zeros(4);pred=[];weights=[];support=[]
    for t in range(300,len(a)):
        # Directed edges from each earlier draw to its successor, centered by target frequency.
        src=a[:t-1];dst=a[1:t];last=a[t-1]
        trans=src.T@dst
        edge=trans/trans.sum(1,keepdims=True)
        graph=last@edge@edge-dst.mean(0)
        k=src@last
        # Count all shared triples/quadruples with the previous draw.
        tri=k*(k-1)*(k-2)//6
        quad=tri*(k-3)//4
        def shift(w):return w@(dst-P)/(100+w.sum())
        experts=np.array([np.full(45,P),P+.5*graph,P+shift(tri),P+shift(quad)])
        w=softmax(logw)
        q=w@experts
        if t>=700:
            pred.append(q);weights.append(w);support.append([sum(tri>0),sum(quad>0)])
        logw=.99*logw-2*((experts-a[t])**2).sum(1)
    return np.array(pred),np.array(weights),np.array(support)
q,w,s=run(y)
assert np.allclose(q.sum(1),6) and q.min()>0 and q.max()<1
for stop in (701,980,1256):
    altered=y[:stop].copy();altered[-1]=np.roll(altered[-1],1)
    np.testing.assert_allclose(run(altered)[0],q[:stop-700])
ix=np.argsort(-q,axis=1,kind='stable')[:,:30].reshape(-1,5,6)
assert all(len(set(a.flatten()))==30 for a in ix)
n=len(q)
h=y[np.arange(700,1256)[:,None,None],ix].sum(2)
bonus=b[np.arange(700,1256)[:,None,None],ix].sum(2)
with open('rounds_v62.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['round','ticket','n1','n2','n3','n4','n5','n6','hits','bonus','uniform','graph','triple','quad','prior_triple_draws','prior_quad_draws'])
    for i in range(n):
        for j in range(5):writer.writerow([701+i,j+1,*(ix[i,j]+1),h[i,j],bonus[i,j],*w[i],*s[i]])
p5=235/math.comb(45,6)
assert np.isclose(p5,hypergeom.sf(4,45,6,6))
out={};ps=[]
for m in (1,5):
    # With disjoint tickets the hit sum is the count caught by a union of size 6m.
    pm=hypergeom.pmf(np.arange(7),45,6,6*m)
    dist=np.array([1.])
    for _ in range(n):dist=np.convolve(dist,pm)
    z=h[:,:m];cnt=int((z>=5).any(1).sum())
    ps.extend([dist[z.sum():].sum(),binom.sf(cnt-1,n,p5*m)])
    # Independent uniform matched control histories, sampled via the exact union law.
    control=np.concatenate([np.random.default_rng(seed).hypergeometric(6*m,45-6*m,6,(2500,n)).sum(1) for seed in range(62001,62005)])
    out[str(m)]=dict(total=int(z.sum()),mean=float(z.mean()),hist=np.bincount(z.ravel(),minlength=7).tolist(),
      at_least3_rounds=int((z>=3).any(1).sum()),at_least5_rounds=cnt,second=int(((z==5)&(bonus[:,:m]==1)).any(1).sum()),
      expected_5plus=n*m*p5,null_no_5plus=(1-m*p5)**n,blocks=z.reshape(4,-1).mean(1).tolist(),
      control_mean=float(control.mean()/n/m),control95=(np.percentile(control,[2.5,97.5])/n/m).tolist())
result=dict(version='V6.2',scope='reused 701-1256, retrospective',tickets=out,mean_weights=w.mean(0).tolist(),support_rounds=(s>0).sum(0).tolist(),
 brier=float(((q-y[700:])**2).mean()),uniform_brier=P*(1-P),seeds=[62001,62002,62003,62004],control_histories_per_size=10000,
 order=['1 mean','1 five+','5 mean','5 five+'],p=ps,adjusted23=np.minimum(1,np.array(ps)*23).tolist(),
 sha256={f:sha(f) for f in files+['round_1257.json','graph_v62.py','rounds_v62.csv']})
Path('result_V6_2.json').write_text(json.dumps(result,indent=2)+chr(10))
print({k:v for k,v in result.items() if k!='sha256'})
