"""Independent verification using tuples rather than combinatorial indexes."""
import csv,json,sys
from collections import Counter,defaultdict
from itertools import combinations
from statistics import mean
from pathlib import Path
expected=json.loads(Path(__file__).with_name('quad.json').read_text())['real']
with open(sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv') as f:
    rows=[sorted(map(int,row[2:8])) for row in list(csv.reader(f))[1:1255]]
p=6/45
for size in (3,4):
    counts=defaultdict(Counter)
    n=Counter()
    gains,hits=[],[]
    active=0
    for t in range(1,len(rows)):
        keys=list(combinations(rows[t-1],size))
        if t>=500:
            d=[p-mean([(counts[k][j]+100*p)/(n[k]+100) for k in keys]) for j in range(1,46)]
            scale=p/max(p,max(map(abs,d)))
            probs=[p+v*scale for v in d]
            assert min(probs)>=-1e-14 and max(probs)<=1 and abs(sum(probs)-6)<1e-10
            ranked=[round(x,13) for x in probs]
            cutoff=sorted(ranked,reverse=True)[5]
            share=(6-sum(v>cutoff for v in ranked))/ranked.count(cutoff)
            active+=int(any(n[k] for k in keys))
            hits.append(sum(share if ranked[j-1]==cutoff else int(ranked[j-1]>cutoff) for j in rows[t]))
            gains.append(mean((p-(i in rows[t]))**2-(q-(i in rows[t]))**2 for i,q in enumerate(probs,1)))
        for k in keys:
            counts[k].update(rows[t])
            n[k]+=1
    ref=expected[size-3]
    assert len(gains)==754 and active==ref['active']
    assert abs(mean(gains)-ref['gain'])<1e-13 and abs(mean(hits)-ref['hits'])<1e-12
    print(size,mean(gains),mean(hits),active)
