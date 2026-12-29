"""V9.0. Python 3.13, standard library. No external services."""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb, fsum
from pathlib import Path
from statistics import mean
import csv, json, random, sys

base=Path(__file__).parent
with open(sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv') as f:
    rows=[];bonus=[]
    for i,row in enumerate(list(csv.reader(f))[1:1255],1):
        nums=list(map(int,row[2:9]))
        assert int(row[0])==i and len(set(nums))==7 and min(nums)>=1 and max(nums)<=45
        bonus.append(nums[6]-1)
        rows.append(sorted(j-1 for j in nums[:6]))
assert len(rows)==1254
p=6/45
N=754
M=comb(45,6)
levels=(3,4,5,6)

def tickets(order,c):
    m=6-c
    return [frozenset(order[:c]+order[c+i*m:c+(i+1)*m]) for i in range(5)]
def exact(c):
    # Count all winning main sets by shared-core and private-group hits.
    m=6-c
    ways=Counter()
    for a in range(c+1):
        states=Counter({(a,a):comb(c,a)})
        for _ in range(5):
            new=Counter()
            for (used,best),v in states.items():
                for j in range(min(6-used,m)+1):
                    new[used+j,max(best,a+j)]+=v*comb(m,j)
            states=new
        for (used,best),v in states.items():
            ways[best]+=v*comb(45-c-5*m,6-used)
    assert sum(ways.values())==M
    # Independent direct union of all main sets within one swap and second prizes.
    universe=set(range(45))
    sets=tickets(list(range(45)),c)
    one=set(sets);second=set()
    for ticket in sets:
        for missing in ticket:
            for other in universe-ticket:
                draw=(ticket-{missing})|{other}
                one.add(draw);second.add((draw,missing))
    assert len(one)==ways[5]+ways[6] and ways[6]==5
    assert len(second)==1170-(50 if c==5 else 0)
    probs={str(k):sum(v for best,v in ways.items() if best>=k)/M for k in levels}
    probs['second']=len(second)/(39*M)
    return dict(distinct=c+5*m,main5plus=len(one),secondEvents=len(second),prob=probs,
                expected754=probs['5']*N,zero754=(1-probs['5'])**N)
null=[exact(c) for c in range(6)]
def upper(k,n,q):
    if k==0: return 1.0
    return min(1,fsum(comb(n,j)*q**j*(1-q)**(n-j) for j in range(k,n+1)))
n=Counter()
counts=defaultdict(Counter)
def inverse(keys):
    d=[p-sum((counts[key][j]+100*p)/(n[key]+100) for key in keys)/len(keys) for j in range(45)]
    scale=p/max(p,max(map(abs,d)))
    return [p+v*scale for v in d]

seeds=[89001+97*i for i in range(32)]
streams=[random.Random(s) for s in seeds]
names=['triple','quad','blend','quadThenTriple','uniform']
sizes={label:[[Counter() for _ in seeds] for c in range(6)] for label in names}
for t in range(1,len(rows)):
    keys=[list(combinations(rows[t-1],k)) for k in (3,4)]
    if t>=500:
        a,b=map(inverse,keys)
        z=[(x+y)/2 for x,y in zip(a,b)]
        ar,br,zr=([round(v,13) for v in vlist] for vlist in (a,b,z))
        ranks=[ar,br,zr,list(zip(br,ar)),[0]*45]
        for s,r in enumerate(streams):
            ids=list(range(45));r.shuffle(ids)
            for label,rank in zip(names,ranks):
                order=sorted(ids,key=rank.__getitem__,reverse=True)
                for c in range(6):
                    games=tickets(order,c)
                    hits=[len(g.intersection(rows[t])) for g in games]
                    v=sizes[label][c][s]
                    v[max(hits)]+=1
                    if any(h==5 and bonus[t] in g for h,g in zip(hits,games)):
                        v['second']+=1
    for group in keys:
        for key in group:
            counts[key].update(rows[t]);n[key]+=1
ref=json.loads((base/'portfolio.json').read_text())['atLeast']
def report(label,c):
    out={}
    for k,q in null[c]['prob'].items():
        nums=[v['second'] if k=='second' else sum(v[j] for j in range(int(k),7)) for v in sizes[label][c]]
        if c==0 and k!='second':
            assert nums[0]==ref[label][k]['primary'] and mean(nums)==ref[label][k]['mean32']
        pv=upper(nums[0],N,q)
        out[k]=dict(primary=nums[0],mean32=mean(nums),max32=max(nums),p=pv,adjusted=min(1,120*pv))
    return out
print(json.dumps(dict(baseline=null,models={label:[report(label,c) for c in range(6)] for label in names}),indent=2))
