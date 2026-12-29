"""V9.1. Python 3.13, standard library. No external services."""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb, fsum
from pathlib import Path
from statistics import mean
import csv, json, random, sys

base=Path(__file__).parent
with open(sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv') as f:
    rows=[]
    for i,row in enumerate(list(csv.reader(f))[1:1255],1):
        nums=list(map(int,row[2:9]))
        assert int(row[0])==i and len(set(nums))==7 and min(nums)>=1 and max(nums)<=45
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

def inside(m,k):
    # Randomly assign m covered winners to five separate groups of six.
    ways=[1]+[0]*6
    for _ in range(5):
        ways=[sum(ways[s-j]*comb(6,j) for j in range(min(k-1,s)+1)) for s in range(7)]
    return (comb(30,m)-ways[m])/comb(30,m)
def hyper(c):
    return [comb(c,i)*comb(45-c,6-i)/M for i in range(7)]
for k in levels:
    assert abs(sum(w*inside(i,k) for i,w in enumerate(hyper(30)))-null[k]['disjoint'])<1e-12
cuts=[10,15,20,25,30]
def distribution(c):
    prob=hyper(c)
    d=[1.]
    for _ in range(N):
        out=[0.]*(len(d)+6)
        for j,v in enumerate(d):
            for i,w in enumerate(prob):
                out[i+j]+=v*w
        d=out
    assert abs(sum(d)-1)<1e-10
    return d
tails={}
for cut in cuts:
    d=distribution(cut)
    for i in range(len(d)-2,-1,-1):d[i]+=d[i+1]
    tails[cut]=d
seeds=[89001+97*i for i in range(32)]
streams=[random.Random(s) for s in seeds]
names=['triple','quad','blend','quadThenTriple','uniform']

stats={label:[[] for _ in seeds] for label in names}
for t in range(1,len(rows)):
    keys=[list(combinations(rows[t-1],k)) for k in (3,4)]
    if t>=500:
        a,b=map(inverse,keys)
        z=[(x+y)/2 for x,y in zip(a,b)]
        ar,br,zr=([round(v,13) for v in vlist] for vlist in (a,b,z))
        order=[ar,br,zr,list(zip(br,ar)),[0]*45]
        for s,r in enumerate(streams):
            ids=list(range(45));r.shuffle(ids)
            for label,rank in zip(names,order):
                chosen=sorted(ids,key=rank.__getitem__,reverse=True)[:30]
                assert len(set(chosen))==30
                y=[int(i in rows[t]) for i in chosen]
                consec=max(sum(y[i:i+6]) for i in range(0,30,6))
                striped=max(sum(y[i::5]) for i in range(5))
                stats[label][s].append(([sum(y[:c]) for c in cuts],consec,striped))
    for group in keys:
        for key in group:
            counts[key].update(rows[t]);n[key]+=1
ref=json.loads((base/'portfolio.json').read_text())['atLeast']
def report(label):
    trials=stats[label]
    pools={}
    for i,cut in enumerate(cuts):
        nums=[r[0][i] for r in trials[0]]
        v=tails[cut][sum(nums)]
        variants=[mean(r[0][i] for r in s) for s in trials]
        pools[cut]=dict(min32=min(variants),max32=max(variants),blocks=[mean(nums[j*N//6:(j+1)*N//6]) for j in range(6)],mean=mean(nums),expected=6*cut/45,p=v,p20=min(1,20*v),
           first=mean(nums[:377]),second=mean(nums[377:]),
           mean32=mean(mean(r[0][i] for r in s) for s in trials),
           histogram=[nums.count(m) for m in range(7)])
    games={}
    for k in levels:
        results={}
        for j,method in enumerate(['consecutive','striped'],1):
            x=[sum(r[j]>=k for r in s) for s in trials]
            pv=upper(x[0],N,null[k]['disjoint'])
            results[method]=dict(count=x[0],mean32=mean(x),p=pv,p32=min(1,32*pv))
            if j==1:
                assert x[0]==ref[label][str(k)]['primary']
                assert mean(x)==ref[label][str(k)]['mean32']
        games[k]=dict(**results,expectedFair=N*null[k]['disjoint'],
                      expectedRegroup=sum(inside(r[0][-1],k) for r in trials[0]))
    return dict(pools=pools,games=games)
frozen=json.loads((base.parent/'prospective-audit'/'registered.json' if (base.parent/'prospective-audit').exists() else base/'registered.json').read_text())
def actual(item):
    if not item['draw']:return 'pending'
    result={}
    for arm in ('research','control'):
        tickets=item[arm]
        assert len(set(sum(tickets,[])))==30
        main=set(item['draw']['main'])
        hits=[len(main.intersection(ticket)) for ticket in tickets]
        result[arm]=dict(covered=sum(hits),best=max(hits),missed=sorted(main-set(sum(tickets,[]))))
    return result
print(json.dumps(dict(registered={x['round']:actual(x) for x in frozen},models={label:report(label) for label in names},
                      random30=hyper(30),conditional5=[inside(i,5) for i in range(7)]),indent=2))
