"""V10.7. Replay V10.6 frozen predictions with lagged features. Python 3.13."""
import json,csv,sys
from pathlib import Path
from math import exp,comb,log2
from statistics import mean
base=Path(__file__).parent
prior=json.loads((base/'fusion106.json').read_text())
assert prior['models'][:2]==['w52','w169'] and prior['models'][-1]=='switch'
audit=prior['audit']
assert [a[0] for a in audit]==list(range(701,1257))
with open(sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv') as f:
    data=list(csv.reader(f))[1:1255]
assert [int(a[0]) for a in data]==list(range(1,1255))
rows=[list(map(int,a[2:9])) for a in data]
src=base.parent/'prospective-audit'/'registered.json'
for rec in json.loads((src if src.exists() else base/'registered.json').read_text()):
    if rec['round'] in (1255,1256):
        d=rec['draw']
        assert d['round']==rec['round']==len(rows)+1
        rows.append(d['main']+[d['bonus']])
assert len(rows)==1256 and all(len(set(r))==7 and 1<=min(r)<=max(r)<=45 for r in rows)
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

def features107(history,past):
    a=sorted(history[-1][:6])
    prev=set(history[-2][:6])
    return [1,(sum(a)-138)/30,(sum(i%2 for i in a)-3),
            (a[-1]-a[0]-33)/7,sum(y-x==1 for x,y in zip(a,a[1:]))-2/3,
            len(set(a)&prev)-.8,(history[-1][-1]-23)/13,
            sum((r[2]>=3)-(r[3]>=3) for r in past[-52:])/4]
def prob(w,x):
    return 1/(1+exp(-sum(a*b for a,b in zip(w,x))))
def fit(samples):
    n=8
    w=[0.]*n
    for _ in range(10):
        H=[[4.*(i==j) for j in range(n)] for i in range(n)]
        g=[-4*v for v in w]
        for x,y in samples:
            u=prob(w,x)
            for i,v in enumerate(x):
                g[i]+=v*(y-u)
                for j,z in enumerate(x):
                    H[i][j]+=v*z*u*(1-u)
        step=solve(H,g)
        w=[v+s for v,s in zip(w,step)]
        if max(map(abs,step))<1e-10:break
    return w
def run(draws,records):
    train={4:[],3:[]}
    out=[]
    for i,r in enumerate(records):
        t=700+i
        x=features107(draws[:t],records[:i])
        if i==0 or (out[-1][3]>=4)!=(out[-1][4]>=4):direct=fit(train[4])
        if i==0 or (out[-1][3]>=3)!=(out[-1][4]>=3):proxy=fit(train[3])
        if i==278:frozen=direct[:]
        ps=[prob(w,x) for w in (direct,proxy,direct if i<278 else frozen)]
        picks=[52 if q>.5 else 169 for q in ps]
        a,b=r[2:4]
        out.append([t+1,*picks[:2],a,b,r[-1],*[a if j==52 else b for j in picks],*ps,picks[2]])
        for h in (4,3):
            if (a>=h)!=(b>=h):train[h].append((x,int(a>=h)))
    return out,train
out,train=run(rows,audit)
assert len(train[4])==13 and len(train[3])==127
# Replace actual draw and both scores from round 979 onward. Choice through 979 must not change.
fake,unused=run(rows[:978]+[[1,2,3,4,5,6,7]]*278,audit[:278]+[[t,0,0,0,0] for t in range(979,1257)])
assert all(a[1:3]+a[9:]==b[1:3]+b[9:] for a,b in zip(out[:279],fake[:279]))
models=['w52','w169','switch','direct','proxy','freeze']
def report107(rs):
    return {k:[sum(r[j]>=h for r in rs) for h in (3,4,5)] for j,k in enumerate(models,3)}
def paired107(j,h):
    a=sum(r[j]>=h>r[5] for r in out)
    b=sum(r[5]>=h>r[j] for r in out)
    return [a,b,min(1,2*sum(comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b))]
rare=[r for r in out if max(r[3:5])>=4]
assert len(rare)==13 and max(max(r[3:5]) for r in out)==4
metrics={}
for j in (6,7,8):
    hits=sum(r[j]>=4 for r in rare)
    metrics[models[j-3]]=dict(paired=[paired107(j,h) for h in (3,4)],
        coinTail=sum(comb(13,i) for i in range(hits,14))/8192,
        bits=sum(log2(2*(r[j+3] if r[3]>=4 else 1-r[j+3])) for r in rare))
print(json.dumps(dict(full=report107(out),first=report107(out[:278]),last=report107(out[278:]),
    metrics=metrics,featureMeans={s:[mean(v) for v in zip(*(x for x,y in train[4] if y==s))] for s in (1,0)},
    audit=out),separators=(',',':')))
