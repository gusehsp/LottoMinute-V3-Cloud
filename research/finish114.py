"""V11.4. Python 3.13, standard library. No external services."""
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
    near=[]
    pair=Counter()
    single=Counter()
    for t in range(1,len(rows)):
        single.update(rows[t-1])
        pair.update(combinations(rows[t-1],2))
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
                        base26=tests[1]
                        pred=[sum(v*m[2][j] for v,m in zip(mixes[26],experts)) for j in range(45)]
                        order=sorted(ids,key=pred.__getitem__,reverse=True)
                        assert sum(base26,[])==order[:30]
                        anchors=[g[:4] for g in base26]
                        kept=set(sum(anchors,[]))
                        def residual(i,j):
                            return 43*pair[min(i,j),max(i,j)]-5*(single[i]+single[j])
                        def complete(limit,mode):
                            free=[v for v in order[:limit] if v not in kept]
                            result=[]
                            for core in anchors:
                                params=[(a*prod(w[i] for i in core)/z,sum(w)-sum(w[i] for i in core),
                                    sum(1/w[i] for i in core),w) for a,(w,z,_) in zip(mixes[26],experts)]
                                if mode=='pair':
                                    affinity={j:sum(residual(i,j) for i in core) for j in free}
                                def score(candidate):
                                    u,v=candidate
                                    if mode=='pair':return affinity[u]+affinity[v]+residual(u,v)
                                    return sum(k*w[u]*w[v]*(1+(s-w[u]-w[v])*(b+1/w[u]+1/w[v])) for k,s,b,w in params)
                                u,v=max(combinations(free,2),key=score)
                                result.append(core+[u,v])
                                free.remove(u);free.remove(v)
                            return result
                        tests=[base26,complete(30,'mass'),complete(45,'mass'),complete(30,'pair'),complete(45,'pair'),picks[2]]
                        for offset in [0,2]:
                            anchors=[g[:offset]+g[offset+2:] for g in base26]
                            kept=set(sum(anchors,[]))
                            tests.extend([complete(30,'mass'),complete(45,'mass')])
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
                    graded=[grade(gs) for gs in tests]
                    ledger.append([t+1,*graded])
                    if graded[0][0]==4:
                        g=next(g for g in base26 if len(set(g)&truth)==4)
                        near.append(dict(round=t+1,missing=sorted((i+1,order.index(i)+1) for i in truth-set(g)),
                            ranks=sorted(order.index(i)+1 for i in truth-set(g)),first4=len(set(g[:4])&truth),
                            hitPositions=[i+1 for i,x in enumerate(g) if x in truth],bonusIn=bonus[t] in g,after=[x[0] for x in graded]))
            for j,x in enumerate(X):
                for k,v in enumerate(x):
                    B[k]+=v*((j in rows[t] or j==bonus[t])-7/45)
                    for l,u in enumerate(x):A[k][l]+=v*u
        for key in keys:counts[key].update(rows[t]);n[key]+=1
    return ledger,locked,near


labels=['26','mass30','mass45','pair30','pair45','random','front30','front45','middle30','middle45']
def stats(rs):
    def one(i):
        wins=sum(r[i][0]>=4>r[1][0] for r in rs)
        losses=sum(r[1][0]>=4>r[i][0] for r in rs)
        return dict(hits=[sum(r[i][0]>=k for r in rs) for k in (3,4,5,6)],
          top2=sum(r[i][2] for r in rs),mean=mean(r[i][1] for r in rs)/5,
          gain4=wins,loss4=losses,possible5=sum(r[i][1]>=5 for r in rs))
    return {k:one(i) for i,k in enumerate(labels,1)}
data,bon=rows,bonus
out,_,near=run(data,bon,11201)
assert len(out)==554 and [x['round'] for x in near]==[725,743,828,889,977,1135,1175,1245]
assert stats(out)['26']['hits']==[79,8,0,0]
assert all(x[1][1]==x[2][1]==x[4][1] for x in out)
_,a,_=run(data[:701],bon[:701],11201)
_,b,_=run(data[:700]+[[0,1,2,3,4,5]],bon[:700]+[6],11201)
assert a==b
print(json.dumps(dict(full=stats(out),first=stats(out[:277]),last=stats(out[277:]),near=near,
    rare=[x for x in out if max(y[0] for y in x[1:])>=5],audit=out),separators=(',',':')))
