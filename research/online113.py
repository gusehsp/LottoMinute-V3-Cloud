"""V11.3. Python 3.13, standard library. No external services."""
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
    windows=(13,26,52,104)
    perf={h:[] for h in windows}
    bad=[0]*4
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
                def blend(h):
                    q=[2**sum(v[j] for v in hist[-h:]) for j in range(4)]
                    return [x/sum(q) for x in q]
                if t>=604:
                    mixes={h:blend(h) for h in windows}
                    chosen=max((52,13,26,104),key=lambda h:sum(perf[h][-52:]))
                    current=mixes[chosen]
                    penal=[v*2**(-min(3,max(0,b-1))) for v,b in zip(current,bad)]
                    damp=[v/sum(penal) for v in penal]
                    if t>=700:
                        def pack(a):
                            # Greedy conditional mass of >=5 matches, including replacements outside the ticket.
                            ranks=[sorted(ids,key=m[2].__getitem__,reverse=True) for m in experts]
                            head=sum(select(a),[])
                            ranks.append(head+[j for j in ids if j not in head])
                            def mass(g):
                                return sum(v*prod(w[i] for i in g)*(1+(sum(w)-sum(w[i] for i in g))*sum(1/w[i] for i in g))/z
                                    for v,(w,z,_) in zip(a,experts))
                            gs=[];used=set()
                            for _ in range(5):
                                opts=[[j for j in order if j not in used][:6] for order in ranks]
                                g=max(opts,key=mass)
                                used.update(g);gs.append(g)
                            return gs
                        tests=[select(mixes[h]) for h in windows]+[select(current),select(damp),pack(damp),picks[2]]
                        assert tests[2]==picks[0]
                # Lock predictions before looking at the new result.
                if t==len(rows)-1:locked=(tests,chosen,damp)
                truth=set(rows[t])
                ratios=[M*prod(w[i] for i in truth)/z for w,z,_ in experts]
                hist.append([log2(v) for v in ratios])
                if t>=604:
                    for h in windows:
                        perf[h].append(log2(sum(x*y for x,y in zip(mixes[h],ratios))))
                bad=[b+1 if y<1 else 0 for b,y in zip(bad,ratios)]
                if t>=700:
                    def grade(tickets):
                        assert len(set(sum(tickets,[])))==30
                        hits=[len(set(g)&truth) for g in tickets]
                        return [max(hits),sum(hits),int(any(h==6 or (h==5 and bonus[t] in g) for h,g in zip(hits,tickets)))]
                    ledger.append([t+1,chosen,log2(sum(x*y for x,y in zip(damp,ratios))),*[grade(gs) for gs in tests]])
            for j,x in enumerate(X):
                for k,v in enumerate(x):
                    B[k]+=v*((j in rows[t] or j==bonus[t])-7/45)
                    for l,u in enumerate(x):A[k][l]+=v*u
        for key in keys:counts[key].update(rows[t]);n[key]+=1
    return ledger,locked

labels=['13','26','52','104','choose','penalty','target5','random']
def stats(rs):
    def one(j):
        return dict(hits=[sum(x[j][0]>=k for x in rs) for k in (3,4,5,6)],
            top2=sum(x[j][2] for x in rs),mean=mean(x[j][1] for x in rs)/5)
    return {k:one(j) for j,k in enumerate(labels,3)}
data,bon=rows,bonus
out,_=run(data,bon,11201)
other,_=run(data,bon,11202)
assert len(out)==554 and [r[1:3] for r in out]==[r[1:3] for r in other]
assert stats(out)['52']['hits']==[79,2,0,0] and sum(r[5][1] for r in out)==2270
_,a=run(data[:701],bon[:701],11201)
_,b=run(data[:700]+[[0,1,2,3,4,5]],bon[:700]+[6],11201)
assert a==b
print(json.dumps(dict(full=stats(out),first=stats(out[:277]),last=stats(out[277:]),
    seed2=stats(other),chosen=Counter(r[1] for r in out),bits=sum(x[2] for x in out),
    rare=[x for x in out if max(y[0] for y in x[3:])>=5],audit=out),separators=(',',':')))
