"""V9.8. Python 3.13, standard library. No external services."""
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
    extra={15:[(0,1),(1,2),(2,3),(3,4),(4,0)],18:[(0,1),(2,3)],20:[],25:[],30:[]}
    if size==25: edges=[(i,(i+1)%5) for i in range(5)]
    if size==30: edges=[]
    edges+=extra[size]
    for i in range(5):
        edges.extend([(i,)]*(6-sum(i in edge for edge in edges)))
    g=[tuple(j for j,e in enumerate(edges) if i in e) for i in range(5)]
    assert len(edges)==size and all(len(x)==6 for x in g)
    assert max(len(set(x)&set(y)) for x,y in combinations(g,2))<=2
    return g

from math import sqrt
sizes=[18,20,25,30]
plans={s:plan(s) for s in sizes}
def solve(A,b):
    mat=[a[:]+[v] for a,v in zip(A,b)]
    for j,r in enumerate(mat):
        pivot=r[j]
        assert pivot>0
        mat[j]=[x/pivot for x in r]
        for k,z in enumerate(mat):
            if k!=j:
                mat[k]=[x-z[j]*y for x,y in zip(z,mat[j])]
    return [r[-1] for r in mat]
def features(t):
    past=[Counter(j for row in rows[t-w:t] for j in row) for w in [4,13,52,104]]
    gap={j:52 for j in range(45)}
    for i in range(t-52,t):
        for j in rows[i]:gap[j]=t-1-i
    prev=set(rows[t-1])
    b=Counter(bonus[t-52:t])
    raw=[[x[j] for x in past]+[gap[j],b[j],int(j==bonus[t-1]),int(j-1 in prev)+int(j+1 in prev)] for j in range(45)]
    cols=[]
    for col in zip(*raw):
        mu=mean(col);sd=sqrt(mean((v-mu)**2 for v in col))
        cols.append([(v-mu)/(sd or 1) for v in col])
    return list(zip(*cols))
def null(size):
    dist=[comb(size,h)*comb(45-size,6-h)/M for h in range(7)]
    q=sum(dist[h]*(size-h)/39 for h in [5,6])
    assert abs(q-size/45*sum(comb(size-1,h)*comb(45-size,6-h)/comb(44,6) for h in [5,6]))<1e-12
    return dict(main=6*size/45,excludedHit=(6/45),joint=q,all7=dist[6]*(size-6)/39,second=30/M)
A=[[2000.*(j==k) for k in range(8)] for j in range(8)]

from math import exp,prod
layout=plans[18]
B=[[0.]*8 for _ in range(3)]
rng=random.Random(89001)

from math import log
from statistics import stdev,median
from bisect import bisect_left,bisect_right
from functools import lru_cache
controls=random.Random(983277)
training=random.Random(980087)
freq=Counter()
pos=[Counter(),Counter()]
neg=Counter()
def pattern(ticket):
    z=sorted(ticket)
    return (sum(z)//20,sum(i%2 for i in z), (z[-1]-z[0])//5,
        sum(y-x==1 for x,y in zip(z,z[1:])),len({i//7 for i in z}),len({i%7 for i in z}),
        len({(i+1)%10 for i in z}),len(prev.intersection(z)),
        int(lastbonus in z),sum(freq[i] for i in z)//5)
def targets(t):
    return [[tuple(rows[t])],[g+(bonus[t],) for g in combinations(rows[t],5)]]
def contrast(x):
    for i,v in enumerate(x):yield (i,v)
def train(t):
    for j,group in enumerate(targets(t)):
        for g in group:pos[j].update(contrast(pattern(g)))
    for _ in range(32):neg.update(contrast(pattern(training.sample(range(45),6))))
def make_scorer():
    # Equal effective mass per draw for the two positive targets.
    weights=[{k:log((pos[j][k]/(1 if j==0 else 6)+10)/(neg[k]/32+10)) for k in set(neg)|set(pos[j])} for j in range(2)]
    @lru_cache(None)
    def score(g):
        features=tuple(contrast(pattern(g)))
        return tuple(round(sum(w.get(k,0) for k in features),12) for w in weights)
    return score
def place(pool,j):
    def value(o):
        return sum(score(tuple(sorted(o[i] for i in game)))[j] for game in layout)
    o=pool[:];best=value(o)
    for _ in range(4):
        move=None
        for a,b in combinations(range(18),2):
            o[a],o[b]=o[b],o[a]
            s=value(o)
            if s>best+1e-10:move=a,b;best=s
            o[a],o[b]=o[b],o[a]
        if move is None:break
        a,b=move;o[a],o[b]=o[b],o[a]
    assert set(o)==set(pool)
    return o
def evaluate(order,t):
    games=[{order[j] for j in g} for g in layout]
    now=set(rows[t])
    hits=[len(now&g) for g in games]
    return dict(best=max(hits),second=any(v==5 and bonus[t] in g for v,g in zip(hits,games)),
        fourBonus=any(v>=4 and bonus[t] in g for v,g in zip(hits,games)),
        covered=len(now.intersection(order)),bonus=bonus[t] in order)

results=[];diagnostics=[];auc=[[],[]]
for t in range(104,len(rows)):
    X=features(t)
    prev=set(rows[t-1]);lastbonus=bonus[t-1]
    freq=Counter(i for g in rows[t-52:t] for i in g)
    if t>=500:
        co=solve(A,B[0])
        rank=[sum(a*v for a,v in zip(co,x)) for x in X]
        ids=list(range(45));rng.shuffle(ids)
        pool=sorted(ids,key=lambda j:round(rank[j],13),reverse=True)[:18]
        score=make_scorer()
        orders=[pool]
        results.append([evaluate(o,t) for o in orders])
        if results[-1][0]['covered']>=5 and results[-1][0]['bonus']:
            tickets=list(combinations(sorted(pool),6))
            valid=[g for g in tickets if bonus[t] in g and len(set(g)&set(rows[t]))==5]
            ranks=[];controls=[]
            for j in range(2):
                best=max(score(g)[j] for g in valid)
                ranks.append(1+sum(score(g)[j]>best for g in tickets))
                sortedvals=sorted(score(g)[j] for g in tickets)
                position={g:1+len(tickets)-bisect_right(sortedvals,score(g)[j]) for g in tickets}
                cutoff=[4280,3396][j]
                if len(valid)==1:
                    controls.append(mean(v<=cutoff for v in position.values()))
                else:
                    success=0
                    for seven in combinations(sorted(pool),7):
                        n_ok=sum(position[seven[:h]+seven[h+1:]]<=cutoff for h in range(7))
                        success+=7 if n_ok>=2 else 6 if n_ok==1 else 0
                    controls.append(success/(7*comb(18,7)))
            diagnostics.append(dict(round=t+1,ranks=ranks,controls=controls))
        score.cache_clear()
    train(t)
    for j,x in enumerate(X):
        for k,v in enumerate(x):
            B[0][k]+=v*((j in rows[t] or j==bonus[t])-7/45)
            for l,u in enumerate(x):A[k][l]+=v*u

prior=json.loads((base/'combo.json').read_text())['diagnostics']
assert [d['ranks'] for d in diagnostics]==[d['ranks'] for d in prior]
def test(j):
    d=[1.]
    for row in diagnostics:
        q=row['controls'][j]
        v=[0.]*(len(d)+1)
        for i,x in enumerate(d):
            v[i]+=x*(1-q);v[i+1]+=x*q
        d=v
    return sum(d[6:])
print(json.dumps(dict(tails=[test(0),test(1)],details=diagnostics),indent=2))
