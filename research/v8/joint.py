"""V9.5. Python 3.13, standard library. No external services."""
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
B=[0.]*8
seeds=[89001+97*i for i in range(32)]
streams=[random.Random(s) for s in seeds]
names=['inverse','ridge','uniform']
stats={(label,s):[[] for _ in seeds] for label in names for s in sizes}
cases=[]
for t in range(1,len(rows)):
    keys=list(combinations(rows[t-1],3))
    if t>=104:X=features(t)
    if t>=500:
        co=solve(A,B)
        preds=[list(map(lambda v:round(v,13),inverse(keys))),[round(sum(a*b for a,b in zip(co,x)),13) for x in X],[0]*45]
        for i,r in enumerate(streams):
            ids=list(range(45));r.shuffle(ids)
            for label,pred in zip(names,preds):
                order=sorted(ids,key=pred.__getitem__,reverse=True)
                for size in sizes:
                    games=[{order[j] for j in g} for g in plans[size]]
                    now=set(rows[t]);pool=set(order[:size]);inc=bonus[t] in pool
                    hits=len(pool&now);matches=[len(g&now) for g in games]
                    second=any(v==5 and bonus[t] in g for v,g in zip(matches,games))
                    assert not second or (hits>=5 and inc)
                    if i==0 and max(matches)>=5:
                        g=games[matches.index(max(matches))]
                        cases.append(dict(round=t+1,model=label,size=size,draw=[j+1 for j in rows[t]],ticket=sorted(j+1 for j in g),bonus=bonus[t]+1,bonusRank=order.index(bonus[t])+1,second=second))
                    stats[label,size][i].append((hits,int(hits>=5 and inc),int(hits==6 and inc),max(matches),int(second)))
    if t>=104:
        target=set(rows[t]+[bonus[t]])
        for j,x in enumerate(X):
            for k,v in enumerate(x):
                B[k]+=v*((j in target)-7/45)
                for l,u in enumerate(x):A[k][l]+=v*u
    for key in keys:
        counts[key].update(rows[t]);n[key]+=1
ref=json.loads((base/'bonus_pool.json').read_text())
def summary(label,s):
    data=stats[label,s]
    assert all(len(x)==N for x in data)
    a=data[0]
    q=null(s)
    hits=sum(x[0] for x in a)
    out=dict(mean=hits/N,excludedHit=(6*N-hits)/((45-s)*N))
    for key,fn in [('joint',lambda x:x[1]),('all7',lambda x:x[2]),('three',lambda x:x[3]>=3),('four',lambda x:x[3]>=4),('five',lambda x:x[3]>=5),('six',lambda x:x[3]==6),('second',lambda x:x[4])]:
        vals=[sum(map(fn,rs)) for rs in data]
        d=dict(primary=vals[0],mean32=mean(vals),first=sum(map(fn,a[:377])),last=sum(map(fn,a[377:])))
        if key in ('joint','all7','second'):
            pv=upper(vals[0],N,q[key])
            d.update(expected=N*q[key],p=pv,adjusted=min(1,pv*24))
        out[key]=d
    # For each covered set, five disjoint second-prize events under uniform relabeling.
    out['conditionalSecondExpected']=sum(5*comb(x[0],5)/comb(s,6) for x in a if x[1])
    if label=='inverse' and s in [18,20]:
        for k,key in enumerate(['three','four','five','six'],3):
            prev=ref['results']['main'][str(s)][str(k)]
            assert out[key]['primary']==prev['primary'] and out[key]['mean32']==prev['mean32']
    return out
result={label:{s:summary(label,s) for s in sizes} for label in names}
print(json.dumps(dict(results=result,plans=plans,cases=cases),indent=2))
