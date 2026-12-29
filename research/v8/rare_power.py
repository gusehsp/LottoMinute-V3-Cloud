"""Fixed-horizon exact binomial power for one prespecified test."""
from math import exp, log1p, fsum
from pathlib import Path
import json
q=json.loads(Path(__file__).with_name('core.json').read_text())['baseline'][0]['prob']['5']
def tail(n,p,k):
    term=exp(n*log1p(-p))
    parts=[term]
    for i in range(1,k):
        term*=(n-i+1)/i*p/(1-p)
        parts.append(term)
    return 1-fsum(parts)
def critical(n):
    k=1
    while tail(n,q,k)>.05:k+=1
    return dict(n=n,k=k,alpha=tail(n,q,k),power2x=tail(n,2*q,k))
grid=[critical(n) for n in range(1000,150001,1000)]
print(json.dumps([critical(754),next(d for d in grid if d['power2x']>=.8)],indent=2))
