"""V11.9: retrospective selection audit. Python 3.13, standard library."""
from pathlib import Path
from collections import Counter
from math import comb
import csv,json,sys
base=Path(__file__).parent
cases=[742,782,848,1172,1245]
models=['local116','repack104','mix169core2','fall13','mix52core4','base26']
def extract(root):
    def read(name):return json.loads((root/(name+'.json')).read_text(encoding='utf-8-sig'))
    def indexed(a):return {x[0]:x for x in a['audit']}
    g=read('greedy104');c=read('core109')
    rep=4+list(g['summary']).index('repack')
    j,k=[1+list(c['summary']).index(name) for name in ['mix_169_2','mix_52_4']]
    g,c,v,w=map(indexed,[g,c,read('cal116'),read('trend118b')])
    return [[t,v[t][2][0],g[t][rep],c[t][j],w[t][3]['fall13'][0],c[t][k],v[t][1][0]] for t in range(701,1255)]
if '--extract' in sys.argv:
    print(json.dumps(extract(Path(sys.argv[1])),separators=(',',':')))
    sys.exit()
audit=json.loads((base/'hits119.json').read_text())
assert [r[0] for r in audit]==list(range(701,1255))
assert [[r[0] for r in audit if r[i]>=5] for i in range(1,7)]==[[t] for t in cases]+[[]]
with open(sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv') as f:
    ds={int(r[0]):sorted(map(int,r[2:8])) for r in list(csv.reader(f))[1:1255]}
def features(t):
    g=ds[t-1]
    return [sum(g),g[-1]-g[0],sum(x%2 for x in g),sum(x<=22 for x in g),
            sum(y-x==1 for x,y in zip(g,g[1:])),len(set(g)&set(ds[t-2]))]
scales=[30,7,1.2,1.2,1,1]
def dist(a,b):return sum(((u-v)/s)**2 for u,v,s in zip(a,b,scales))
fx={r[0]:features(r[0]) for r in audit}
lower=[min(z) for z in zip(*(fx[t] for t in cases))]
upper=[max(z) for z in zip(*(fx[t] for t in cases))]
def similar(t):return all(l<=v<=u for l,v,u in zip(lower,fx[t],upper))
def stats(rs):return [len(rs)]+[sum(x>=h for x in rs) for h in (3,4,5)]
def paired(a,b,h):
    w=sum(x>=h>y for x,y in zip(a,b));l=sum(y>=h>x for x,y in zip(a,b))
    return [w,l,min(1,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))]
def replay(records,k=52):
    past=[];ret=[]
    for r in records:
        t=r[0]
        # Only previously observed hits. Break ties by 3+ then original 26-round model.
        near=sorted(past,key=lambda q:(dist(fx[t],fx[q[0]]),-q[0]))[:k]
        idx=max([6,1,2,3,4,5],key=lambda i:(sum(q[i]>=4 for q in near),sum(q[i]>=3 for q in near)))
        ret.append([t,models[idx-1],r[idx],r[6]])
        past.append(r)
    return ret
def result(x):
    a=[r[2] for r in x];b=[r[3] for r in x]
    return dict(selected=stats(a),base=stats(b),paired=[paired(a,b,h) for h in (3,4,5)],choices=Counter(r[1] for r in x))
def comparison(records):
    return dict(n=len(records),base=stats([r[6] for r in records]),anyOfFive=stats([max(r[1:6]) for r in records]))
rest=[r for r in audit if r[0] not in cases]
full=replay(audit);clean=replay(rest)
assert all(a[1]==b[1] for a,b in zip(full,replay([[r[0],*r[1:]] if r[0]<978 else [r[0]]+[0]*6 for r in audit])) if a[0]<=978)
print(json.dumps(dict(features={t:fx[t] for t in cases},lower=lower,upper=upper,
    matches=comparison([r for r in rest if similar(r[0])]),others=comparison([r for r in rest if not similar(r[0])]),
    full=result(full),removed=result(clean),first=result(clean[:274]),last=result(clean[274:]),
    caseChoices=[r for r in full if r[0] in cases],fixed={k:stats([r[i] for r in rest]) for i,k in enumerate(models,1)},
    sensitivity={k:dict(all=result(replay(audit,k)),excluded=result(replay(rest,k))) for k in (13,26,104)},
    audit=clean),separators=(',',':')))
