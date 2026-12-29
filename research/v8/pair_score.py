"""V9.7. Python 3.13, standard library. No external services."""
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
def optimize(start,m,b,sign):
    cache={}
    # Relative score for five main slots plus one bonus slot, not a probability.
    # Sum over all six assignments of the bonus role.
    odds=[exp(x/(6/45)) for x in m]
    ratio=[exp(y*45)/v for y,v in zip(b,odds)]
    def objective(order):
        total=0.
        for game in layout:
            mult=1.;s=0.
            for k in game:
                x=order[k]
                mult*=odds[x];s+=ratio[x]
            v=mult*s
            if sign:
                key=tuple(order[k] for k in game)
                if key not in cache:
                    cache[key]=exp(sign*sum(pair[a][d] for a,d in combinations(key,2)))
                v*=cache[key]
            total+=v
        return total
    o=start[:]
    best=objective(o)
    for _ in range(4):
        move=None
        for i,j in combinations(range(18),2):
            o[i],o[j]=o[j],o[i]
            score=objective(o)
            if score>best+1e-11:
                best=score;move=i,j
            o[i],o[j]=o[j],o[i]
        if move is None:break
        i,j=move
        o[i],o[j]=o[j],o[i]
    assert set(start)==set(o) and objective(o)>=objective(start)-1e-10
    return o
def evaluate(order,t):
    games=[{order[j] for j in g} for g in layout]
    now=set(rows[t])
    hits=[len(now&g) for g in games]
    return dict(best=max(hits),second=any(v==5 and bonus[t] in g for v,g in zip(hits,games)),
        fourBonus=any(v>=4 and bonus[t] in g for v,g in zip(hits,games)),
        covered=len(now.intersection(order)),bonus=bonus[t] in order)
# Two-way centering removes the additive frequency of each endpoint.
marg=[0]*45
joint=[[0]*45 for _ in range(45)]
def update(t):
    both=rows[t]+[bonus[t]]
    for a in both:
        marg[a]+=1
        for d in both:
            if a!=d:joint[a][d]+=1
for t in range(104):update(t)
def residual(t):
    q=7*6/(45*44)
    center=[6*(x-t*7/45)/43 for x in marg]
    scale=.04/sqrt(15*t*q*(1-q))
    v=[[scale*(joint[a][d]-t*q-center[a]-center[d]) if a!=d else 0 for a in range(45)] for d in range(45)]
    assert all(abs(sum(row))<1e-10 for row in v)
    return v
results=[]
diagnostics=[]
for t in range(104,len(rows)):
    X=features(t)
    if t>=500:
        co=[solve(A,b) for b in B]
        rank,m,b=[[sum(a*v for a,v in zip(w,x)) for x in X] for w in co]
        assert max(abs(x-y-z) for x,y,z in zip(rank,m,b))<1e-10
        ids=list(range(45));rng.shuffle(ids)
        pool=sorted(ids,key=lambda j:round(rank[j],13),reverse=True)[:18]
        pair=residual(t)
        orders=[optimize(pool,m,b,sign) for sign in (0,1,-1)]
        results.append([evaluate(o,t) for o in orders])
        # Post-scoring diagnostics only. No outcome is fed into any ranking.
        if results[-1][0]['covered']>=5 and results[-1][0]['bonus']:
            odds=[exp(x/(6/45)) for x in m]
            ratio=[exp(y*45)/v for y,v in zip(b,odds)]
            def score(ticket):
                return prod(odds[i] for i in ticket)*sum(ratio[i] for i in ticket)
            allgames=list(combinations(sorted(pool),6))
            vals=[score(g) for g in allgames]
            pairscore=[sum(pair[i][j] for i,j in combinations(g,2)) for g in allgames]
            valid=[i for i,g in enumerate(allgames) if bonus[t] in g and len(set(g)&set(rows[t]))==5]
            assert len(valid)==comb(results[-1][0]['covered'],5)
            ranks=[]
            for sign in (0,1,-1):
                scores=[v*exp(sign*z) for v,z in zip(vals,pairscore)]
                target=max(scores[i] for i in valid)
                ranks.append(1+sum(v>target+1e-11 for v in scores))
            diagnostics.append(dict(round=t+1,valid=len(valid),ranks=ranks))

    for j,x in enumerate(X):
        main=j in rows[t];extra=j==bonus[t]
        for k,v in enumerate(x):
            B[0][k]+=v*((main or extra)-7/45)
            B[1][k]+=v*(main-6/45)
            B[2][k]+=v*(extra-1/45)
            for l,u in enumerate(x):A[k][l]+=v*u
    update(t)
# Exact fair probabilities. Separate four-plus-bonus from actual 2nd.
hist=Counter()
for h in range(7):
    for sel in combinations(range(18),h):
        hist[max(len(set(sel).intersection(g)) for g in layout)]+=comb(27,6-h)
assert sum(hist.values())==M
probs={str(k):sum(v for h,v in hist.items() if h>=k)/M for k in levels}
probs['second']=30/M
# Given the bonus belongs to one ticket, at least four of the other five must be drawn.
# Two such events cannot coincide: the tickets have at most one more shared ball.
probs['fourBonus']=5*6/45*(5*comb(39,2)+39)/comb(44,6)
names=['v96','positive','negative']
def summarize(indexes):
    out={}
    for i,label in enumerate(names):
        rr=[results[t-501][i] for t in indexes]
        out[label]={}
        for k,q in probs.items():
            cases=[t for t,x in zip(indexes,rr) if (x['best']>=int(k) if k.isdigit() else x[k])]
            pv=upper(len(cases),len(rr),q)
            out[label][k]=dict(count=len(cases),expected=len(rr)*q,p=pv,adjusted=min(1,18*pv))
            if k not in ['3','4']:out[label][k]['rounds']=cases
    return out
allrows=summarize(range(501,1255))
ref=json.loads((base/'placement.json').read_text())
assert [x['ranks'][0] for x in diagnostics]==[x['bestRank'] for x in ref['diagnostics']]
for k in probs:assert allrows['v96'][k]['count']==ref['full']['joint'][k]['count']
from statistics import median
from math import comb
rankStats={}
for i,name in enumerate(names):
    a=[x['ranks'][i] for x in diagnostics]
    nwin=sum(x['ranks'][i]<x['ranks'][0] for x in diagnostics)
    rankStats[name]=dict(median=median(a),mean=mean(a),best=min(a),wins=nwin,
        best5=sum(r<=5 for r in a),best10pct=sum(r<=1856 for r in a))
print(json.dumps(dict(rankStats=rankStats,diagnostics=diagnostics,full=allrows,exclude=summarize([t for t in range(501,1255) if t not in (746,1191)]),
    focus={t:dict(zip(names,results[t-501])) for t in (746,1191)},
    halves=[summarize(range(501,878)),summarize(range(878,1255))]),indent=2))
