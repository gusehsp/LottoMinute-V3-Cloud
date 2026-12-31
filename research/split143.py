"""Exploratory historical split. No new prospective candidate."""
from single143 import ROOT,rank,load,digest,check,layouts,interval,Counter,combinations,Path,sys,json
from functools import lru_cache

def features(past,gs):
    f=Counter(i for g in past for i in g[:6])
    e=Counter(p for g in past for p in combinations(g[:6],2))
    recent=Counter(i for g in past[-13:] for i in g[:6])
    x=[[sum(f[i] for i in g),sum(recent[i] for i in g),
        sum(e[p]>=2 for p in combinations(g,2)),sum(e[p] for p in combinations(g,2))]
       for g in gs]
    return [[5*v-sum(z[j] for z in x) for j,v in enumerate(row)] for row in x]

def audit(rows,get):
    frozen=json.loads((ROOT/'summary143.json').read_text(encoding='utf-8-sig'))
    ref=json.loads((ROOT/'summary142.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==ref['history']==frozen['history'])
    xy=[0]*4
    xx=[0]*4
    hits=[]
    log=[]
    for start,period,_ in ref['choices']:
        t=start-(start-102)%int(period)
        gs=get(t)
        for r in range(start,min(start+13,1254)):
            past=rows[r-52:r]
            x=features(past,gs)
            base=rank(gs,past)[0]
            log.append([r+1,gs[base]])
            if r==700:
                weights=[a/b for a,b in zip(xy,xx)]
            if r>=700:
                pick=max(range(5),key=lambda j:sum(a*b for a,b in zip(x[j],weights)))
            y=[len(set(g)&set(rows[r][:6])) for g in gs]
            if r<700:
                for j in range(4):
                    xy[j]+=sum(v[j]*z for v,z in zip(x,y))
                    xx[j]+=sum(v[j]**2 for v in x)
            else:
                hits.append((y[base],y[pick],int(base==pick)))
    check(digest(log)==frozen['ledger'] and len(hits)==554)
    return dict(earlyXY=xy,earlyXX=xx,same=sum(x[2] for x in hits),
                hits=[[sum(x[j]>=k for x in hits) for k in (3,4,5,6)] for j in (0,1)],
                meanDelta=interval([b-a for a,b,_ in hits]))

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    @lru_cache(None)
    def get(t):
        return layouts(rows[t-52:t])[0]['five']
    print(json.dumps(audit(rows,get)))
