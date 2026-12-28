"""V5.72. Retrospective overlap prediction. Python, NumPy and SciPy."""
from pathlib import Path
import csv,json,hashlib,math
import numpy as np
from scipy.special import gammaln
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
f='history_1254.csv'
assert sha(f)=='d147ca0a56c6d01b12537c554696929038c1fb6134f00a05a3fa4ca93fa53948'
rows=sorted((int(r[0].replace(',','')),list(map(int,r[1:8]))) for r in list(csv.reader(open(f,encoding='utf-8-sig')))[1:] if r)
assert [i for i,x in rows]==list(range(1,1255))
assert all(len(set(x))==7 and min(x)>0 and max(x)<=45 for i,x in rows)
d=[set(x[:6]) for i,x in rows]
x=np.array([len(a&b) for a,b in zip(d,d[1:])])
# Under independent uniform draws, the conditional overlap law is constant given any prefix.
p=np.array([math.comb(6,k)*math.comb(39,6-k)/math.comb(45,6) for k in range(7)])
assert abs(p.sum()-1)<1e-14
prior=100*p
def counts(x):
    code=np.minimum(x[:,:-1],2)*7+x[:,1:]
    return np.bincount((code+21*np.arange(len(x))[:,None]).ravel(),minlength=len(x)*21).reshape(-1,3,7)
def marginal(n):
    return (gammaln(n+prior)-gammaln(prior)).sum(-1)+gammaln(100)-gammaln(100+n.sum(-1))
def score(x,start=701):
    a,b=counts(x[:,:start-2]),counts(x)
    cond=(marginal(b)-marginal(a)).sum(1)
    pooled=marginal(b.sum(1))-marginal(a.sum(1))
    fair=((b-a)*np.log(p)).sum((1,2))
    return np.stack([cond-fair,cond-pooled],1)
# Independent one-step implementation checks prefix indexing and update order.
n=np.zeros((3,7)); logs=[]; states=[]
for t in range(3,1255):
    s=min(2,x[t-3]); k=x[t-2]
    if t>=701:
        q=(n[s]+prior)/(n[s].sum()+100)
        u=(n.sum(0)+prior)/(n.sum()+100)
        logs.append(np.log(q[k]/np.array([p[k],u[k]])))
        states.append([s,k])
    n[s,k]+=1
obs=score(x[None])[0]
np.testing.assert_allclose(obs,np.sum(logs,0),atol=1e-9)
for stop in (800,1000,1254):
    np.testing.assert_allclose(score(x[None,:stop-1])[0],np.sum(logs[:stop-700],0),atol=1e-9)
seeds=[72001,72002,72003,72004]
def simulate(seed):
    rng=np.random.default_rng(seed)
    return np.vstack([score(rng.choice(7,(512,len(x)),p=p)) for _ in range(16)])
null=np.vstack([simulate(s) for s in seeds])
pv=(1+(null>=obs-1e-10).sum(0))/(1+len(null))
out=dict(version='V5.72',rounds=[701,1254],scope='reused historical main numbers only, exploratory',prior_strength=100,
    states_0_1_2plus=[[len(v),float(np.mean(v))] for s in range(3) for v in [[k for j,k in states if j==s]]],
    contrasts=['conditional minus uniform','conditional minus pooled'],log_score_sum=obs.tolist(),
    blocks=[a.sum(0).tolist() for a in np.array_split(logs,4)],seeds=seeds,N=len(null),upper_p=pv.tolist(),
    bonferroni_two_only=np.minimum(1,2*pv).tolist(),null95=np.percentile(null,[2.5,97.5],axis=0).tolist(),
    sha256={k:sha(k) for k in [f,'conditional72.py']})
Path('result_V5_72.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
