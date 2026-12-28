"""Fixed-horizon, one-sided binomial power on a 2% sample-size grid."""
import json, math
from pathlib import Path
from statistics import NormalDist
P=6/45

def tail(n,k,p):
    if k<=0: return 1.
    if k>n: return 0.
    if k<n*p: return 1-tail(n,n-k+1,1-p)
    g=math.lgamma
    v=math.exp(g(n+1)-g(k+1)-g(n-k+1)+k*math.log(p)+(n-k)*math.log1p(-p))
    s=v
    while k<n and v>1e-16:
        v*=(n-k)*p/((k+1)*(1-p))
        s+=v
        k+=1
    return s

def critical(n,a):
    k=math.ceil(n*P+NormalDist().inv_cdf(1-a)*math.sqrt(n*P*(1-P)))
    while tail(n,k,P)>a: k+=1
    while tail(n,k-1,P)<=a: k-=1
    return k

def run(m):
    a=.05/m
    out={}
    n=1254
    while len(out)<len(hot):
        k=critical(n,a)
        for b,q in hot:
            if b in out: continue
            power=tail(n,k,q)
            if n==1254: initial[b]=power
            if power>=.8:
                out[b]=dict(n=n,k=k,power=power,alpha=tail(n,k,P),power1254=initial[b])
        n=math.ceil(n*1.02)
        assert n<5000000
    return out

assert abs(tail(6,3,.5)-42/64)<1e-12
hot=json.loads(Path(__file__).with_name('bayes.json').read_text())['hot']
initial={}
print(json.dumps({m:run(m) for m in (1,45)},indent=2))
