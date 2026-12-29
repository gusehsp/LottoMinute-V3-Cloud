"""V9.3. Python 3.13, standard library. No external services."""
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
    extra={15:[(0,1),(1,2),(2,3),(3,4),(4,0)],18:[(0,1),(2,3)],20:[]}
    edges+=extra[size]
    for i in range(5):
        edges.extend([(i,)]*(6-sum(i in edge for edge in edges)))
    g=[tuple(j for j,e in enumerate(edges) if i in e) for i in range(5)]
    assert len(edges)==size and all(len(x)==6 for x in g)
    assert max(len(set(x)&set(y)) for x,y in combinations(g,2))<=2
    return g
sizes=[15,18,20]
plans={s:plan(s) for s in sizes}
def fair(size):
    masks=[sum(1<<i for i in g) for g in plans[size]]
    hist=Counter()
    for h in range(7):
        for subset in combinations(range(size),h):
            mask=sum(1<<i for i in subset)
            hist[max((mask&x).bit_count() for x in masks)]+=comb(45-size,6-h)
    assert sum(hist.values())==M
    probs={k:sum(v for j,v in hist.items() if j>=k)/M for k in levels}
    assert abs(probs[5]-1175/M)<1e-13 and abs(probs[6]-5/M)<1e-13
    return probs
baseline={s:fair(s) for s in sizes}
ref=json.loads((base/'cover20.json').read_text())
assert plans[20]==[tuple(x) for x in ref['layout']]
seeds=[89001+97*i for i in range(32)]
rngs=[random.Random(s) for s in seeds]
records={(method,s):[[] for _ in seeds] for method in ('main','plusBonus') for s in sizes}
priorBonus=defaultdict(Counter)
bgain=[];audit=[];rare=[]
for t in range(1,len(rows)):
    keys=list(combinations(rows[t-1],3))
    if t>=500:
        main=inverse(keys)
        bp=[mean([(priorBonus[key][j]+100/45)/(n[key]+100) for key in keys]) for j in range(45)]
        assert abs(sum(bp)-1)<1e-10
        scores={'main':[round(x,13) for x in main],
                'plusBonus':[round(x+y,13) for x,y in zip(main,bp)]}
        # Bonus is evaluated separately and is never used to train its own forecast.
        bgain.append(mean((1/45-(j==bonus[t]))**2-(bp[j]-(j==bonus[t]))**2 for j in range(45)))
        for i,r in enumerate(rngs):
            ids=list(range(45));r.shuffle(ids)
            for method,rank in scores.items():
                order=sorted(ids,key=rank.__getitem__,reverse=True)
                for size in sizes:
                    games=[{order[j] for j in g} for g in plans[size]]
                    now=set(rows[t])
                    match=[len(g&now) for g in games]
                    best=max(match)
                    second=any(h==5 and bonus[t] in g for h,g in zip(match,games))
                    records[method,size][i].append((best,int(second),len(now.intersection(order[:size]))))
                    if best>=5:
                        g=games[match.index(best)]
                        missing=now-g
                        item=dict(method=method,size=size,round=t+1,seed=seeds[i],
                                  missed=[j+1 for j in missing],missedRank=[order.index(j)+1 for j in missing],
                                  extra=[j+1 for j in g-now],bonus=bonus[t]+1,bonusRank=order.index(bonus[t])+1,
                                  second=second,matched=best)
                        rare.append(item)
                        if method=='main' and size==20:audit.append(item)
    for key in keys:
        counts[key].update(rows[t]);priorBonus[key][bonus[t]]+=1;n[key]+=1
assert [(x['round'],x['seed']) for x in audit]==[(x['round'],x['seed']) for x in ref['rare'] if x['model']=='new']
def evaluate(method,size):
    runs=records[method,size]
    assert all(len(rs)==N for rs in runs)
    out={}
    for k in levels:
        vals=[sum(x[0]>=k for x in rs) for rs in runs]
        prob=baseline[size][k]
        pv=upper(vals[0],N,prob)
        out[k]=dict(primary=vals[0],mean32=mean(vals),fair=N*prob,p=pv,adjusted=min(1,30*pv))
        if method=='main' and size==20:
            assert vals[0]==ref['results'][str(k)]['new'] and mean(vals)==ref['results'][str(k)]['new32']
    vals=[sum(x[1] for x in rs) for rs in runs]
    pv=upper(vals[0],N,30/M)
    out['second']=dict(primary=vals[0],mean32=mean(vals),fair=N*30/M,p=pv,adjusted=min(1,30*pv))
    out['pool']=dict(average=mean(x[2] for x in runs[0]),expected=6*size/45,atLeast5=sum(x[2]>=5 for x in runs[0]))
    return out
print(json.dumps(dict(results={method:{s:evaluate(method,s) for s in sizes} for method in scores},
    bonusGain=dict(mean=mean(bgain),first=mean(bgain[:377]),second=mean(bgain[377:])),
    plans=plans,priorAudit=audit,rare=rare),indent=2))
