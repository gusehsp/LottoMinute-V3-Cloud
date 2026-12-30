"""V12.1. Python 3.13, standard library. No external services."""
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


# Conditional non-appearance rates. No odds from the ranking model enter training.
def exclusion_features(past):
    recent=Counter(j for r in past[-13:] for j in r)
    prior=Counter(j for r in past[-52:-13] for j in r)
    prev=set(past[-1])
    for j in range(45):
        gap=next((i for i,r in enumerate(reversed(past[-26:])) if j in r),26)
        state=sum(gap>=x for x in (1,3,6,10,16,26))
        short=min(5,recent[j])
        long=min(4,prior[j]//2)
        neighbor=int(j-1 in prev)+int(j+1 in prev)
        yield (('gap',state),('rate',short,long),('neighbor',state,neighbor),('number',j,short))
def exclusion_replay(history,inputs):
    totals=Counter();absent=Counter()
    out=[];locked=[]
    for t in range(52,len(history)):
        xx=list(exclusion_features(history[:t]))
        if t>=526:
            rid,(order,_,ids),_,b=inputs[t-526]
            assert rid==t+1
            risk=[mean((absent[k]+130)/(totals[k]+150) for k in f) for f in xx]
            safe=sorted(ids,key=risk.__getitem__)
            pos={j:i for i,j in enumerate(order)}
            neg={j:i for i,j in enumerate(safe)}
            # Test the exclusion set alone with the original order, then rank fusion.
            def retain(pool):
                return [j for j in order if j in pool]
            def fuse(weight):
                pool=set(sorted(order,key=lambda j:weight*pos[j]+neg[j])[:30])
                return retain(pool)
            protected=set(order[:15])
            shortlist=protected|set([j for j in safe if j not in protected][:15])
            lists=[order[:30],retain(set(safe[:30])),fuse(1),fuse(3),retain(shortlist),ids[:30]]
            base_set=set(lists[0]);target=set(lists[2])
            def key121(j):return (pos[j]+neg[j],pos[j])
            incoming=sorted(target-base_set,key=key121)
            outgoing=sorted(base_set-target,key=key121,reverse=True)
            assert len(incoming)==len(outgoing)
            for cap in (1,2,3):
                swap=dict(zip(outgoing[:cap],incoming[:cap]))
                same=[swap.get(j,j) for j in lists[0]]
                lists.extend([retain(set(same)),same])
            # Retain the equal-fusion layout, restoring missing originals to vacated slots.
            for cap in (0,1,2):
                restore=dict(zip(incoming[cap:],outgoing[cap:]))
                layout=[restore.get(j,j) for j in lists[2]]
                assert set(layout)==(base_set-set(outgoing[:cap]))|set(incoming[:cap])
                lists.append(layout)
            locked.append(lists)
        truth=set(history[t])
        if t>=526:
            def grade(z):
                assert len(set(z))==len(z)==30
                gs=[z[i:i+6] for i in range(0,30,6)]
                hits=[len(set(g)&truth) for g in gs]
                lost=6-sum(hits)
                assert lost==len(truth-set(z))
                return [max(hits),lost,int(any(h==6 or h==5 and b in g for h,g in zip(hits,gs))),
                    len((set(z)-set(lists[0]))&truth),len((set(lists[0])-set(z))&truth)]
            out.append([rid,*map(grade,lists)])
        for j,ff in enumerate(xx):
            totals.update(ff)
            if j not in truth:absent.update(ff)
    return out,locked
audit,locks=exclusion_replay(rows,data)
for t in (527,701,978,1254):
    altered=rows[:t-1]+[[0,1,2,3,4,5]]
    assert exclusion_replay(altered,data)[1][-1]==locks[t-527]
if len(sys.argv)>3:
    ref=json.load(open(sys.argv[3],encoding='utf-8-sig'))['audit']
    assert len(ref)==len(audit)==728
    assert all(x[0]==y[0] and x[1][:3]==[y[4][0],6-y[4][1],y[4][2]] for x,y in zip(audit,ref))
names=['base','exclude','equal','weighted','protect','random']
names+=['rank1','slot1','rank2','slot2','rank3','slot3','restore0','restore1','restore2']
if len(sys.argv)>4:
    prior=json.load(open(sys.argv[4],encoding='utf-8-sig'))['audit']
    assert prior==[x[:7] for x in audit]
def report(a):
    def one(i):
        z=[x[i] for x in a]
        misses=sum(x[1] for x in z)
        gained=sum(x[3] for x in z);lost=sum(x[4] for x in z)
        assert sum(x[1][1] for x in a)-misses==gained-lost
        def paired(h):
            w=sum(x[i][0]>=h>x[1][0] for x in a);l=sum(x[1][0]>=h>x[i][0] for x in a)
            return [w,l,min(1,2*sum(comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))]
        return dict(missed=misses,change=[gained,lost],cover5=sum(x[1]<=1 for x in z),
            cover6=sum(x[1]==0 for x in z),hits=[sum(x[0]>=h for x in z) for h in (3,4,5,6)],
            top2=sum(x[2] for x in z),rare=[x[0] for x in a if x[i][0]>=5],
            paired=[paired(h) for h in (3,4,5)])
    return {k:one(i) for i,k in enumerate(names,1)}
early=report(audit[:174])
pool=['base','equal']+names[6:]
selected=max(pool,key=lambda k:(early[k]['hits'][1],-early[k]['missed'],early[k]['hits'][0]))
# For disjoint sets of six, two tickets cannot both have four main hits.
q4=5*sum(comb(6,j)*comb(39,6-j) for j in range(4,7))/M
fair4={}
for name,r in report(audit[174:]).items():
    x=r['hits'][1]
    u=upper(x,554,q4)
    fair4[name]=[u,min(1.,9*u)]
def paired_interval(i,refIndex=1):
    a=[r[refIndex][1]-r[i][1] for r in audit[174:]]
    g=random.Random(12001)
    # circular 26-round blocks, positive means fewer lost winners
    b=[sum((a+a)[j:j+26]) for j in range(554)]
    c=[sum((a+a)[j:j+8]) for j in range(554)]
    z=sorted((sum(g.choices(b,k=21))+g.choice(c))/554 for _ in range(10000))
    return [mean(a),z[249],z[9749]]
intervals={k:paired_interval(i) for i,k in enumerate(names,1)}
def comparison(i):
    a=audit[174:]
    win=sum(x[i][0]>=4>x[3][0] for x in a)
    loss=sum(x[3][0]>=4>x[i][0] for x in a)
    return dict(vsEqualMiss=paired_interval(i,3),vsEqual4=[win,loss,min(1,2*sum(comb(win+loss,j) for j in range(min(win,loss)+1))/2**(win+loss))],
        averageSwaps=mean(len(set(x[0])-set(x[i-1])) for x in locks[174:]),
        fourRounds=[x[0] for x in a if x[i][0]>=4])
comp={k:comparison(i) for i,k in enumerate(names,1)}
print(json.dumps(dict(comparison=comp,fair4=fair4,expected4=554*q4,intervals=intervals,early=early,selected=selected,main=report(audit[174:]),
    first=report(audit[174:451]),last=report(audit[451:]),audit=audit),separators=(',',':')))
