"""V9.2. Python 3.13, standard library. No external services."""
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
def baseline(k):
    w=sum(comb(6,i)*comb(39,6-i) for i in range(k,7))
    disjoint=(5*w-(comb(5,2)*comb(6,3)**2 if k==3 else 0))/M
    distinct=(comb(M,5)-comb(M-w,5))/comb(M,5)
    # Independent integer check: count draws where all five groups miss the threshold.
    ways=[1]+[0]*6
    for _ in range(5):
        ways=[sum(ways[s-j]*comb(6,j) for j in range(min(k-1,s)+1)) for s in range(7)]
    miss=sum(ways[s]*comb(15,6-s) for s in range(7))
    assert (M-miss)/M==disjoint
    if k==6: assert distinct==disjoint
    return dict(single=w/M,disjoint=disjoint,distinct=distinct)
null={k:baseline(k) for k in levels}
def upper(k,n,q):
    if k==0: return 1.0
    return min(1,fsum(comb(n,j)*q**j*(1-q)**(n-j) for j in range(k,n+1)))
n=Counter()
counts=defaultdict(Counter)
def inverse(keys):
    d=[p-sum((counts[key][j]+100*p)/(n[key]+100) for key in keys)/len(keys) for j in range(45)]
    scale=p/max(p,max(map(abs,d)))
    return [p+v*scale for v in d]


# Ten rank positions shared by two tickets, one for each pair of tickets.
edges=list(combinations(range(5),2))
layout=[tuple([i for i,e in enumerate(edges) if j in e]+[10+2*j,11+2*j]) for j in range(5)]
old=[tuple(range(6*i,6*i+6)) for i in range(5)]
assert all(len(set(x)&set(y))==1 for x,y in combinations(layout,2))
assert sorted(Counter(sum(layout,())).values())==[1]*10+[2]*10
all6=list(combinations(range(20),6))
assert len(all6)==38760
# Exact counts conditional on m covered winning balls.
def conditional(m):
    buckets=Counter()
    masks=[sum(1<<i for i in g) for g in layout]
    for subset in combinations(range(20),m):
        v=sum(1<<i for i in subset)
        buckets[max((v&mask).bit_count() for mask in masks)]+=1
    assert sum(buckets.values())==comb(20,m)
    return {k:sum(v for j,v in buckets.items() if j>=k)/comb(20,m) for k in levels}
cond=[conditional(m) for m in range(7)]
fair={k:sum(comb(20,m)*comb(25,6-m)*cond[m][k] for m in range(7))/M for k in levels}
for k in [4,5,6]:assert abs(fair[k]-null[k]['disjoint'])<1e-14
rngs=[random.Random(89001+97*i) for i in range(32)]
records=[[] for _ in rngs]
ranks=[]
rare=[]
for t in range(1,len(rows)):
    keys=list(combinations(rows[t-1],3))
    if t>=500:
        pred=[round(x,13) for x in inverse(keys)]
        for seed,rng in enumerate(rngs):
            ids=list(range(45));rng.shuffle(ids)
            order=sorted(ids,key=pred.__getitem__,reverse=True)
            if seed==0:
                # Sum of inclusion forecasts = expected matches under those forecasts.
                w=[round(pred[j]*10**13) for j in order[:20]]
                vals=[w[a]+w[b]+w[c]+w[d]+w[e]+w[f] for a,b,c,d,e,f in all6]
                assert vals[0]==max(vals)
                chosen=[sum(w[i] for i in g) for g in layout]
                assert sum(chosen)==sum(w)+sum(w[:10])
                ranks.append([1+sum(v>u for v in vals) for u in chosen])
            games=[[{order[j] for j in group} for group in plan] for plan in [layout,old]]
            now=set(rows[t])
            record=[len(now.intersection(order[:20]))]
            for game in games:
                hits=[len(g&now) for g in game]
                record.extend([max(hits),int(any(v==5 and bonus[t] in g for v,g in zip(hits,game)))])
            for j in [0,1]:
                if record[1+2*j]>=5:
                    g=max(games[j],key=lambda z:len(z&now))
                    rare.append(dict(model=['new','old'][j],round=t+1,seed=89001+97*seed,
                                     ticket=sorted(i+1 for i in g),matched=sorted(i+1 for i in g&now),
                                     bonus=bonus[t]+1,second=bool(record[2+2*j])))
            records[seed].append(record)
    for key in keys:
        counts[key].update(rows[t]);n[key]+=1
ref=json.loads((base/'pool.json').read_text())['models']['triple']
main=records[0]
assert len(main)==N and mean(x[0] for x in main)==ref['pools']['20']['mean']
out={}
for k in levels:
    new,prior=([sum(row[j]>=k for row in rs) for rs in records] for j in [1,3])
    assert prior[0]==ref['games'][str(k)]['consecutive']['count']
    assert mean(prior)==ref['games'][str(k)]['consecutive']['mean32']
    pos=sum(row[1]>=k>row[3] for row in main)
    neg=sum(row[3]>=k>row[1] for row in main)
    pv=upper(new[0],N,fair[k])
    paired=upper(pos,pos+neg,.5)
    out[k]=dict(new=new[0],old=prior[0],new32=mean(new),old32=mean(prior),
        first=sum(row[1]>=k for row in main[:377]),second=sum(row[1]>=k for row in main[377:]),
        newOnly=pos,oldOnly=neg,pairedP=paired,fairP=pv,adjusted4=min(1,pv*4),
        fairCount=N*fair[k],randomRegroup=sum(cond[x[0]][k] for x in main))
# Conditional on prior information the overlap of old and new tickets is fixed.
# Paired tails are descriptive because future overlaps can depend on earlier draws.
print(json.dumps(dict(rare=rare,rounds=N,scored=len(all6)*N,layout=layout,
    averageRank=[mean(a) for a in zip(*ranks)],poolHistogram=[sum(x[0]==m for x in main) for m in range(7)],
    conditional=cond,fair=fair,results=out,
    secondPrize=dict(new=sum(x[2] for x in main),old=sum(x[4] for x in main),
                     expected=N*5*6/M)),indent=2))
