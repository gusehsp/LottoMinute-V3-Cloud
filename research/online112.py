"""V11.2. Python 3.13, standard library. No external services."""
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



from math import sqrt,prod,log2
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

def distribution(scores):
    # Smooth rank ties, exact normalizer over unordered samples without replacement.
    w=[2**((sum(y<x for y in scores)+(scores.count(x)-1)/2-22)/176) for x in scores]
    def es(xs):
        d=[1.]+[0.]*6
        for x in xs:
            for i in range(6,0,-1):d[i]+=x*d[i-1]
        return d
    z=es(w)[6]
    marg=[]
    for j,x in enumerate(w):
        marg.append(x*es(w[:j]+w[j+1:])[5]/z)
    assert abs(sum(marg)-6)<1e-10
    return w,z,marg
def run(data,bonuses,seed):
    global rows,bonus,n,counts
    rows=data;bonus=bonuses
    n=Counter();counts=defaultdict(Counter)
    A=[[2000.*(j==k) for k in range(8)] for j in range(8)]
    B=[0.]*8
    rng=random.Random(seed)
    hist=[];ledger=[]
    for t in range(1,len(rows)):
        keys=list(combinations(rows[t-1],3))
        if t>=104:
            X=features(t)
            if t>=500:
                co=solve(A,B)
                ridge=[round(sum(a*v for a,v in zip(co,x)),13) for x in X]
                def freq(span):
                    f=Counter(i for r in rows[t-span:t] for i in r)
                    return [f[j] for j in range(45)]
                experts=[distribution(s) for s in (ridge,inverse(keys),freq(52),freq(169))]
                raw=[2**sum(v[j] for v in hist[-52:]) for j in range(4)]
                weights=[v/sum(raw) for v in raw]
                ids=list(range(45));rng.shuffle(ids)
                def select(a):
                    pred=[sum(v*model[2][j] for v,model in zip(a,experts)) for j in range(45)]
                    order=sorted(ids,key=pred.__getitem__,reverse=True)
                    return [order[i:i+6] for i in range(0,30,6)]
                eq=[.25]*4
                picks=[select(weights),select(eq),[ids[i:i+6] for i in range(0,30,6)]]
                # Lock predictions before looking at the new result.
                if t==len(rows)-1:locked=(picks,weights)
                truth=set(rows[t])
                ratios=[M*prod(w[i] for i in truth)/z for w,z,_ in experts]
                hist.append([log2(v) for v in ratios])
                if t>=700:
                    def grade(tickets):
                        assert len(set(sum(tickets,[])))==30
                        hits=[len(set(g)&truth) for g in tickets]
                        return [max(hits),sum(hits),int(any(h==6 or (h==5 and bonus[t] in g) for h,g in zip(hits,tickets)))]
                    ledger.append([t+1,*[grade(gs) for gs in picks],
                        log2(sum(a*b for a,b in zip(weights,ratios))),log2(mean(ratios)),weights])
            for j,x in enumerate(X):
                for k,v in enumerate(x):
                    B[k]+=v*((j in rows[t] or j==bonus[t])-7/45)
                    for l,u in enumerate(x):A[k][l]+=v*u
        for key in keys:counts[key].update(rows[t]);n[key]+=1
    return ledger,locked
def summary(rs):
    def stats(i):
        return dict(atLeast=[sum(r[i][0]>=h for r in rs) for h in (3,4,5,6)],
            top2=sum(r[i][2] for r in rs),mean=mean(r[i][1] for r in rs)/5)
    return dict(adaptive=stats(1),equal=stats(2),uniform=stats(3),
        bits=[fsum(r[i] for r in rs) for i in (4,5)])
original=rows,bonus
out,_=run(*original,11201)
assert len(out)==554
other,_=run(*original,11202)
assert all(a[4:]==b[4:] for a,b in zip(out,other))
for last in (701,978,1254):
    data,bon=original
    _,a=run(data[:last],bon[:last],11201)
    _,b=run(data[:last-1]+[[0,1,2,3,4,5]],bon[:last-1]+[6],11201)
    assert a==b
print(json.dumps(dict(full=summary(out),first=summary(out[:277]),last=summary(out[277:]),
    seed2=summary(other),rare=[r[0] for r in out if r[1][0]>=5],audit=out),separators=(',',':')))
