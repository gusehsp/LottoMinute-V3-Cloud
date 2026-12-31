"""V12.3: one swap after the V12.2 four52 choice. Standard library only."""
from pathlib import Path
import sys,runpy,contextlib,io,json
from itertools import combinations
from collections import Counter
from math import comb,prod
root=Path(__file__).parent
with contextlib.redirect_stdout(io.StringIO()):
    src=runpy.run_path(str(root/'limit121.py'))
audit,locks,inputs=map(src.get,['audit','locks','data'])
rows=src['rows']
pairs=Counter()
for g in rows[:700]:pairs.update(combinations(g,2))
def select(gs,models):
    def mass(g):
        return sum(c*prod(w[i] for i in g)*(1+(sum(w)-sum(w[i] for i in g))*sum(1/w[i] for i in g)) for w,c in models)
    def together(g):
        return sum(pairs[q] for q in combinations(sorted(g),2))
    def scores(g):return mass(g),together(g)
    old=list(map(scores,gs))
    gains=[1e-16,0,0]
    winners=[gs]*3
    menu=[gs]
    for i,j in combinations(range(5),2):
        for x in gs[i]:
            for y in gs[j]:
                a=[v if v!=x else y for v in gs[i]]
                b=[v if v!=y else x for v in gs[j]]
                u,v=scores(a),scores(b)
                dm=u[0]+v[0]-old[i][0]-old[j][0]
                dp=u[1]+v[1]-old[i][1]-old[j][1]
                candidate=gs.copy()
                candidate[i],candidate[j]=a,b
                menu.append(candidate)
                for k,d in enumerate((dm,dp,-dp)):
                    if d>gains[k]:winners[k]=candidate;gains[k]=d
    assert len(menu)==361
    return [gs]+winners,menu
log=[]
for n in range(174,len(audit)):
    t,(order,models,ids),main,bonus=inputs[n]
    assert t==audit[n][0]==527+n
    lead=sum(int(x[15][0]>=4)-int(x[1][0]>=4) for x in audit[n-52:n])
    z=locks[n][14 if lead>0 else 0]
    groups=[z[i:i+6] for i in range(0,30,6)]
    chosen,menu=select(groups,models)
    assert all(set(sum(gs,[]))==set(z) for gs in chosen)
    truth=set(main)
    def grade(gs):
        h=[len(set(g)&truth) for g in gs]
        return [max(h),int(any(v==6 or v==5 and bonus in g for v,g in zip(h,gs)))]
    scored=list(map(grade,chosen))
    assert scored[0]==[audit[n][15 if lead>0 else 1][j] for j in (0,2)]
    m=len(set(z)&truth)
    possible=[grade(g) for g in menu] if scored[0][0]>=4 else []
    seven=truth|{bonus}
    # With six or more eligible balls in the pool, replace each outsider once.
    steps=6-max(len(set(g)&seven) for g in groups) if len(set(z)&seven)>=6 else None
    assert (steps is not None and steps<=1)==any(x[1] for x in possible)
    log.append([t,int(lead>0),m,int(bonus in z),scored,sum(x[0]>=5 for x in possible),sum(x[1] for x in possible),steps])
    pairs.update(combinations(sorted(main),2))
def report(a):
    def one(i):
        def paired(h):
            w=sum(r[4][i][0]>=h>r[4][0][0] for r in a)
            l=sum(r[4][0][0]>=h>r[4][i][0] for r in a)
            return [w,l,min(1,2*sum(comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))]
        return dict(hits=[sum(r[4][i][0]>=h for r in a) for h in (3,4,5,6)],
            top2=sum(r[4][i][1] for r in a),paired=[paired(h) for h in (3,4,5)],
            rare=[r[0] for r in a if r[4][i][0]>=5])
    return {k:one(i) for i,k in enumerate(['four52','mass','together','apart'])}
ref=json.loads((root/'summary122.json').read_text())
assert len(log)==554 and sum(x[1] for x in log)==151 and sum(6-x[2] for x in log)==1060
for key,a in [('full',log),('first',log[:277]),('last',log[277:])]:
    assert report(a)['four52']['hits']==ref[key]['four52']['hits']
print(json.dumps(dict(full=report(log),first=report(log[:277]),last=report(log[277:]),
    minSwaps=Counter('outside' if r[7] is None else str(r[7]) for r in log),near=[r for r in log if r[4][0][0]>=4],audit=log),separators=(',',':')))
