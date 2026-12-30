"""V11.7. Python 3.13, standard library. No external services."""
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

def forecast(locked,res,n):
    order,models,ids=locked
    raw=marginal(models)
    assert sorted(order)==list(range(45))
    fixed=raw.copy()
    adaptive=raw.copy()
    for pos,j in enumerate(order):
        fixed[j]+=0.01 if 18<=pos<27 else -0.0025
        adaptive[j]+=res[pos//9]/(900+9*n)
    for probs in (fixed,adaptive):
        assert abs(sum(probs)-6)<1e-8 and min(probs)>0 and max(probs)<1
    return [order]+[sorted(order,key=v.__getitem__,reverse=True) for v in (fixed,adaptive)],[raw,fixed,adaptive]
def trial(inputs):
    res=[0.]*5
    audit=[]
    for n,(t,locked,truth,bonus) in enumerate(inputs):
        ranks,probs=forecast(locked,res,n)
        assert set(ranks[0][:30])==set(ranks[1][:30])
        actual=set(truth)
        def grade(r):
            games=[r[i:i+6] for i in range(0,30,6)]
            hits=[len(actual&set(g)) for g in games]
            return [max(hits),sum(hits),int(any(h==6 or (h==5 and bonus in g) for g,h in zip(games,hits)))]
        bands=[ranks[0][j:j+9] for j in range(0,45,9)]
        observed=[len(actual&set(b)) for b in bands]
        expected=[sum(probs[0][j] for j in b) for b in bands]
        loss=[sum((v-(j in actual))**2 for j,v in enumerate(a))/45 for a in probs]
        audit.append([t,observed,expected,loss,*map(grade,ranks)])
        res=[s+h-e for s,h,e in zip(res,observed,expected)]
    return audit
def fair(n,count):
    # Conditional on any past order, each fixed 9-number band is hypergeometric.
    q=[comb(9,i)*comb(36,6-i)/M for i in range(7)]
    d=[1.]
    for _ in range(n):
        a=[0.]*(len(d)+6)
        for j,v in enumerate(d):
            for i,x in enumerate(q):a[i+j]+=x*v
        d=a
    assert abs(sum(d)-1)<1e-9
    p=sum(d[count:])
    return [p,min(1,5*p)]
def report(a):
    def stats(j):
        win=sum(x[j][0]>=4>x[4][0] for x in a)
        lost=sum(x[4][0]>=4>x[j][0] for x in a)
        return dict(atLeast=[sum(x[j][0]>=h for x in a) for h in (3,4,5,6)],
            top2=sum(x[j][2] for x in a),mean=mean(x[j][1] for x in a)/5,
            brier=mean(x[3][j-4] for x in a),gainLoss4=[win,lost],rare=[x[0] for x in a if x[j][0]>=5])
    def paired(j,h):
        w=sum(x[j][0]>=h>x[4][0] for x in a)
        l=sum(x[4][0]>=h>x[j][0] for x in a)
        return [w,l,min(1,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))]
    hits=[sum(v) for v in zip(*(x[1] for x in a))]
    return dict(period=[a[0][0],a[-1][0]],bandHits=hits,rate=hits[2]/(9*len(a)),expected=mean(x[2][2] for x in a)/9,
        fairTail=fair(len(a),hits[2]),paired={k:[paired(j,h) for h in (3,4,5)] for j,k in [(5,"fixed"),(6,"adaptive")]},base=stats(4),fixed=stats(5),adaptive=stats(6))
early=trial(data[:174])
main=trial(data[174:])
assert sum(x[1][2] for x in main)==720
assert [sum(x[4][0]>=h for x in main) for h in (3,4,5)]==[79,8,0]
if len(sys.argv)>3:
    ref=json.load(open(sys.argv[3],encoding='utf-8-sig'))['audit']
    assert len(ref)==554 and all(x[4]==y[1] for x,y in zip(main,ref))
print(json.dumps(dict(early=report(early),main=report(main),first=report(main[:277]),last=report(main[277:]),
    quarters=[report(main[i:j]) for i,j in [(0,138),(138,277),(277,415),(415,554)]],audit=early+main),separators=(',',':')))
