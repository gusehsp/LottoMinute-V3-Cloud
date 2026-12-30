"""V11.8. Python 3.13, standard library. No external services."""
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
                ids=list(range(45));rng.shuffle(ids)
                if t>=526:
                    raw=[2**sum(v[j] for v in hist[-26:]) for j in range(4)]
                    mix=[v/sum(raw) for v in raw]
                    pred=[sum(v*model[2][j] for v,model in zip(mix,experts)) for j in range(45)]
                    order=sorted(ids,key=pred.__getitem__,reverse=True)
                    locked=[order,[[w,a/z] for a,(w,z,_) in zip(mix,experts)],ids]
                    ledger.append([t+1,locked,rows[t],bonus[t]])
                hist.append([log2(M*prod(w[i] for i in rows[t])/z) for w,z,_ in experts])
            for j,x in enumerate(X):
                for k,v in enumerate(x):
                    B[k]+=v*((j in rows[t] or j==bonus[t])-7/45)
                    for l,u in enumerate(x):A[k][l]+=v*u
        for key in keys:counts[key].update(rows[t]);n[key]+=1
    return ledger

data=run(rows,bonus,11201)
assert [v[0] for v in data]==list(range(527,1255))
if len(sys.argv)>2:
    assert data[174:]==json.load(open(sys.argv[2],encoding="utf-8-sig"))

def marginal(models):
    result=[0.]*45
    for w,c in models:
        # c = mixture weight divided by sixth elementary symmetric sum.
        e=[1.]+[0.]*6
        for v in w:
            for h in range(6,0,-1):e[h]+=v*e[h-1]
        for i,v in enumerate(w):
            a=1.
            for h in range(1,6):a=e[h]-v*a
            result[i]+=c*v*a
    assert abs(sum(result)-6)<1e-10
    return result


def predict(past,locked):
    order,models,ids=locked
    raw=marginal(models)
    plans={'base':(order,raw)}
    for w in (26,13,52):
        a=Counter(i for r in past[-w:] for i in r)
        b=Counter(i for r in past[-2*w:-w] for i in r)
        delta=[a[i]-b[i] for i in range(45)]
        assert sum(delta)==0
        if w==26:
            trend=sorted(ids,key=delta.__getitem__,reverse=True)
        for name,sign in [('rise',1),('fall',-1)]:
            pr=[x+sign*0.001*sqrt(26/w)*d for x,d in zip(raw,delta)]
            assert abs(sum(pr)-6)<1e-8 and min(pr)>0 and max(pr)<1
            plans[name+str(w)]=(sorted(order,key=pr.__getitem__,reverse=True),pr)
    return plans,trend
def grade(order,prob,main,b):
    games=[order[j:j+6] for j in range(0,30,6)]
    assert len(set(sum(games,[])))==30
    h=[len(main&set(g)) for g in games]
    return [max(h),sum(h),int(any(v==6 or (v==5 and b in g) for v,g in zip(h,games))),
        mean((p-int(i in main))**2 for i,p in enumerate(prob))]
audit=[]
for t,locked,truth,b in data:
    plans,trend=predict(rows[:t-1],locked)
    if t==701:
        # Select once by mean calibration loss, including the unadjusted alternative.
        chosen=min(plans,key=lambda k:mean(x[3][k][3] for x in audit))
    main=set(truth)
    audit.append([t,len(main&set(trend[:9])),len(main&set(trend[-9:])),
        {k:grade(order,pr,main,b) for k,(order,pr) in plans.items()}])
if len(sys.argv)>3:
    prior=json.load(open(sys.argv[3],encoding='utf-8-sig'))['audit']
    assert len(prior)==len(audit) and all(x[0]==y[0] and x[3]['base'][:3]==y[4] for x,y in zip(audit,prior))
def report(a):
    def stats(k):
        def paired(h):
            wins=sum(r[3][k][0]>=h>r[3]['base'][0] for r in a)
            lost=sum(r[3]['base'][0]>=h>r[3][k][0] for r in a)
            p=min(1.,2*sum(comb(wins+lost,j) for j in range(min(wins,lost)+1))/2**(wins+lost))
            return [wins,lost,p,min(1.,18*p)]
        v=[x[3][k] for x in a]
        return dict(hits=[sum(y[0]>=h for y in v) for h in (3,4,5,6)],top2=sum(y[2] for y in v),
            mean=mean(y[1] for y in v)/5,brier=mean(y[3] for y in v),
            paired=[paired(h) for h in (3,4,5)],rare=[r[0] for r in a if r[3][k][0]>=5])
    return dict(period=[a[0][0],a[-1][0]],trendHits=[sum(x[i] for x in a) for i in (1,2)],
        methods={k:stats(k) for k in plans})
# Post hoc sensitivity, separate from initial tests.
sensitivity=[]
for scale in (.5,.75,1,1.25,1.5):
    scores=[]
    for t,(order,models,ids),truth,b in data[174:]:
        recent=Counter(i for row in rows[t-14:t-1] for i in row)
        before=Counter(i for row in rows[t-27:t-14] for i in row)
        prob=[v+scale*.001*sqrt(2)*(before[i]-recent[i]) for i,v in enumerate(marginal(models))]
        rank=sorted(order,key=prob.__getitem__,reverse=True)
        v=grade(rank,prob,set(truth),b)
        if scale==1:assert v[:3]==audit[t-527][3]['fall13'][:3]
        scores.append(v)
        if t==1172:
            ticket=max([rank[i:i+6] for i in range(0,30,6)],key=lambda g:len(set(g)&set(truth)))
            example=dict(ticket=sorted(x+1 for x in ticket),main=sorted(x+1 for x in truth),bonus=b+1,maxHit=v[0])
    sensitivity.append(dict(scale=scale,hits=[sum(x[0]>=h for x in scores) for h in (3,4,5,6)],
        top2=sum(x[2] for x in scores),example=example))
print(json.dumps(dict(sensitivity=sensitivity,chosen=chosen,early=report(audit[:174]),main=report(audit[174:]),
    first=report(audit[174:451]),last=report(audit[451:]),audit=audit),separators=(',',':')))
