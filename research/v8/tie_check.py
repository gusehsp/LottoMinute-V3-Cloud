"""V9.4. Python 3.13, standard library. No external services."""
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
def upper(k,n,q):
    if k==0: return 1.0
    return min(1,fsum(comb(n,j)*q**j*(1-q)**(n-j) for j in range(k,n+1)))
n=Counter()
counts=defaultdict(Counter)
def inverse(keys):
    d=[p-sum((counts[key][j]+100*p)/(n[key]+100) for key in keys)/len(keys) for j in range(45)]
    scale=p/max(p,max(map(abs,d)))
    return [p+v*scale for v in d]



def plan(size):
    edges=list(combinations(range(5),2))
    extra={15:[(0,1),(1,2),(2,3),(3,4),(4,0)],18:[(0,1),(2,3)],20:[]}
    edges+=extra[size]
    for i in range(5):
        edges.extend([(i,)]*(6-sum(i in edge for edge in edges)))
    g=[tuple(j for j,e in enumerate(edges) if i in e) for i in range(5)]
    assert len(edges)==size and all(len(x)==6 for x in g)
    assert max(len(set(x)&set(y)) for x,y in combinations(g,2))<=2
    return g
sizes=[15,18,20]
plans={s:plan(s) for s in sizes}
def fair(size):
    masks=[sum(1<<i for i in g) for g in plans[size]]
    hist=Counter()
    for h in range(7):
        for subset in combinations(range(size),h):
            mask=sum(1<<i for i in subset)
            hist[max((mask&x).bit_count() for x in masks)]+=comb(45-size,6-h)
    assert sum(hist.values())==M
    probs={k:sum(v for j,v in hist.items() if j>=k)/M for k in levels}
    assert abs(probs[5]-1175/M)<1e-13 and abs(probs[6]-5/M)<1e-13
    return probs
baseline={s:fair(s) for s in sizes}

from fractions import Fraction
from math import prod
from collections import defaultdict
from itertools import groupby
ref=json.loads((base/'bonus_pool.json').read_text())
plan18=plans[18]
streams={s:random.Random(s) for s in (89001,89680)}
out=[]
ties=[]
def tie_report(rank,now,extra):
    groups=[]
    for key,g in groupby(sorted(range(45),key=rank.__getitem__,reverse=True),key=rank.__getitem__):
        groups.append(set(g))
    def signature(ticket):
        return tuple(len(g.intersection(ticket)) for g in groups)
    def denom(sig):
        return prod(comb(len(g),k) for g,k in zip(groups,sig))
    wins=signature(now)
    masks=[]
    start=0
    for g in groups:
        masks.append(set(range(start,start+len(g))))
        start+=len(g)
    def shape(row):
        return tuple(len(g.intersection(row)) for g in masks)
    def exact(games):
        count=Counter(map(shape,games))
        return Fraction(count[wins],denom(wins))
    viable=[i+1 for i,g in enumerate(plan18) if shape(g)==wins]
    allgames=set(tuple(sorted(g)) for s in sizes for g in plans[s])
    alternatives=[signature((now-{j})|{extra}) for j in now]
    # Distinct games share at most two balls, so simultaneous rank 1/2 is impossible.
    def second(games):
        count=Counter(map(shape,games))
        return sum(Fraction(count[s],denom(s)) for s in alternatives)
    # Independent feasibility test via sorted score lists.
    def fits(ticket,game):
        vals=sorted((rank[j] for j in ticket),reverse=True)
        return vals==[sortedRank[i] for i in game]
    sortedRank=sorted(rank,reverse=True)
    for s in sizes:
        assert (exact(plans[s])>0)==any(fits(now,g) for g in plans[s])
        assert (second(plans[s])>0)==any(fits((now-{j})|{extra},g) for j in now for g in plans[s])
    return dict(second18=float(second(plan18)),secondPossible=[s for s in sizes if second(plans[s])],
        groups=list(map(len,groups)),winners=wins,possible=viable,
        denominator=denom(wins),prob=float(exact(plan18)),anySize=float(exact(allgames)),
        any32=float(1-(1-exact(plan18))**32))
for t in range(1,len(rows)):
    keys=list(combinations(rows[t-1],3))
    pairs=list(combinations(rows[t-1],2))
    if t>=500:
        rank=[round(x,13) for x in inverse(keys)]
        pair=[round(x,13) for x in inverse(pairs)]
        orders={}
        for seed,rng in streams.items():
            ids=list(range(45));rng.shuffle(ids)
            orders[str(seed)]=sorted(ids,key=rank.__getitem__,reverse=True)
            if seed==89001:
                orders['pairTie']=sorted(ids,key=lambda i:(rank[i],pair[i]),reverse=True)
        now=set(rows[t])
        row={'round':t+1}
        for method,order in orders.items():
            games=[{order[i] for i in g} for g in plan18]
            hits=[len(g&now) for g in games]
            row[method]=dict(maximum=max(hits),pool=len(set(order[:18])&now),
               second=int(any(h==5 and bonus[t] in g for h,g in zip(hits,games))))
        report=tie_report(rank,now,bonus[t])
        if report['anySize']>0 or report['secondPossible']:ties.append(dict(round=t+1,**report))
        out.append(row)
    for key in keys+pairs:
        counts[key].update(rows[t]);n[key]+=1
assert len(out)==754 and out[746-501]['89680']['maximum']==6
assert [r['round'] for r in out if r['89680']['maximum']>=5]==[746]
for k in levels:
    assert sum(r['89001']['maximum']>=k for r in out)==ref['results']['main']['18'][str(k)]['primary']
def describe(rs):
    result={}
    for method in ['89001','89680','pairTie']:
        m=[r[method] for r in rs]
        v=dict(pool=mean(x['pool'] for x in m),second=sum(x['second'] for x in m))
        for k in levels:
            num=sum(x['maximum']>=k for x in m)
            pv=upper(num,len(m),baseline[18][k])
            v[k]=dict(count=num,fair=len(m)*baseline[18][k],p=pv,adjusted=min(1,12*pv))
        result[method]=v
    return result
def chance(label):
    return 1-prod((1-x[label])**32 for x in ties)
print(json.dumps(dict(focus=out[746-501],excluding=describe([r for r in out if r['round']!=746]),
    later=describe([r for r in out if r['round']>746]),all=describe(out),tieCases=ties,
    fixedData32=dict(second18=chance("second18"),size18=chance('prob'),sizes15_18_20=chance('anySize'))),indent=2))
