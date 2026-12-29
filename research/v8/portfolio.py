"""V8.9. Python 3.13, standard library. No external services."""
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
def gain(pred,now):
    assert abs(sum(pred)-6)<1e-10 and min(pred)>=-1e-12 and max(pred)<=1
    return sum((p-(i in now))**2-(v-(i in now))**2 for i,v in enumerate(pred))/45
def fractional(pred,now):
    r=[round(v,13) for v in pred]
    c=sorted(r,reverse=True)[5]
    f=(6-sum(x>c for x in r))/r.count(c)
    return sum(f if r[i]==c else int(r[i]>c) for i in now)
seeds=[89001+97*i for i in range(32)]
streams=[random.Random(s) for s in seeds]
names=['triple','quad','blend','quadThenTriple','uniform']
sizes={k:[[] for s in seeds] for k in names}
errors={k:[] for k in names[:3]}
hits={k:[] for k in names[:3]}
for t in range(1,len(rows)):
    keys=[list(combinations(rows[t-1],k)) for k in (3,4)]
    if t>=500:
        a,b=map(inverse,keys)
        z=[(x+y)/2 for x,y in zip(a,b)]
        ar,br,zr=([round(v,13) for v in vlist] for vlist in (a,b,z))
        # Secondary tie-breaker only for the fourth ranking.
        order=[ar,br,zr,list(zip(br,ar)),[0]*45]
        now=set(rows[t])
        for label,pred in zip(names,(a,b,z)):
            errors[label].append(gain(pred,now))
            hits[label].append(fractional(pred,now))
        for s,r in enumerate(streams):
            ids=list(range(45));r.shuffle(ids)
            for label,rank in zip(names,order):
                chosen=sorted(ids,key=rank.__getitem__,reverse=True)[:30]
                assert len(set(chosen))==30
                scores=[len(now.intersection(chosen[j:j+6])) for j in range(0,30,6)]
                sizes[label][s].append(max(scores))
    for group in keys:
        for key in group:
            counts[key].update(rows[t]);n[key]+=1
ref=json.loads((base/'quad.json').read_text())['real']
for i,k in enumerate(names[:2]):
    assert abs(mean(errors[k])-ref[i]['gain'])<1e-13
    assert abs(mean(hits[k])-ref[i]['hits'])<1e-12
def metrics(x):
    return dict(gain=mean(x),first=mean(x[:377]),second=mean(x[377:]))
def report(label):
    a=sizes[label]
    assert all(len(x)==N for x in a)
    results={}
    for k in levels:
        nums=[sum(x>=k for x in seq) for seq in a]
        pv=upper(nums[0],N,null[k]['disjoint'])
        results[k]=dict(primary=nums[0],mean32=mean(nums),minimum=min(nums),maximum=max(nums),
                        p=pv,adjusted=min(1,16*pv))
    return results
out=dict(n=N,seeds=seeds,baseline=null,brierGain={k:metrics(x) for k,x in errors.items()},
         top6={k:mean(x) for k,x in hits.items()},atLeast={k:report(k) for k in names})
print(json.dumps(out,indent=2))
