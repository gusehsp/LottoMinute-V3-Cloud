"""V14.0: fixed-pool ablation of repeated triples and quadruples."""
from collections import Counter
from itertools import combinations
from functools import lru_cache
from math import comb
from pathlib import Path
import sys,json,random
from tickets139 import scores, PAIRS, preserve
from engine130 import load,grade,check,digest,group
from pool132 import SEEDS,NULL,tail
from transfer131 import interval

ROOT=Path(__file__).parent
LABELS=('pair','triple','quad','five')

def layouts(hist):
    z=scores(hist,52)
    base=preserve(sorted(PAIRS,key=z.get,reverse=True),z)
    pool=set(sum(base,[]))
    counts={k:Counter(c for g in hist[-52:] for c in combinations(g[:6],k)
                       if pool.issuperset(c)) for k in (2,3,4)}
    repeat=[sum(v>=2 for v in counts[k].values()) for k in (3,4)]
    @lru_cache(None)
    def value(g):
        # Concentrate support on five-subsets. Scores are heuristics, not odds.
        parts=[0,0,0]
        support=[0]*6
        for k in (2,3,4):
            for c in combinations(g,k):
                n=max(0,counts[k].get(c,0)-1)
                if n:
                    parts[k-2]+=n
                    for i,x in enumerate(g):
                        if x not in c:
                            support[i]+=(k-1)*n
        return parts[1],parts[2],sum(x*x for x in support)
    def improve(idx):
        gs=[tuple(g) for g in base]
        for _ in range(8):
            best=0
            for i,j in combinations(range(5),2):
                a,b=gs[i],gs[j]
                before=value(a)[idx]+value(b)[idx]
                for x in a:
                    for y in b:
                        u=tuple(sorted(y if v==x else v for v in a))
                        v=tuple(sorted(x if w==y else w for w in b))
                        gain=value(u)[idx]+value(v)[idx]-before
                        if gain>best:
                            best=gain
                            move=i,j,u,v
            if not best:
                break
            i,j,u,v=move
            gs[i],gs[j]=u,v
        return [list(g) for g in gs]
    models=dict(pair=base,triple=improve(0),quad=improve(1),five=improve(2))
    for gs in models.values():
        check(len(gs)==5 and all(len(g)==6 for g in gs) and set(sum(gs,[]))==pool and len(pool)==30)
    value.cache_clear()
    return models,repeat

def summarize(rs):
    hits=[sum(r[0]>=k for r in rs) for k in (3,4,5,6)]
    return dict(hits=hits,top2=sum(r[2] for r in rs),
                covered=sum(r[1] for r in rs),allSix=sum(r[1]==6 for r in rs))

def audit(rows,start,stop):
    rs={k:[] for k in (*LABELS,*[str(s) for s in SEEDS])}
    trace=[]
    events=[]
    changed=Counter()
    repeats=[]
    for t in range(start,stop,26):
        models,r=layouts(rows[:t])
        repeats.append(r)
        for k in LABELS:
            changed[k]+=models[k]!=models['pair']
        pool=sorted(sum(models['pair'],[]))
        for seed in SEEDS:
            models[str(seed)]=group(random.Random(seed*10000+t).sample(pool,30))
        trace.append((t,models))
        for r,g in enumerate(rows[t:min(stop,t+26)],t+1):
            for k,gs in models.items():
                rs[k].append(grade(gs,set(g[:6]),g[6]))
                if rs[k][-1][0]>=5:
                    for ticket in gs:
                        if len(set(ticket)&set(g[:6]))>=5:
                            events.append(dict(model=k,trainedThrough=t,draw=r,
                                ticket=[x+1 for x in ticket],actual=[x+1 for x in g[:6]],
                                bonus=g[6]+1,bonusHit=g[6] in ticket))
    check(all(len(v)==stop-start for v in rs.values()))
    out=dict(events=events,window=[start+1,stop],blocks=len(trace),changed=dict(changed),
             repeatTotals=list(map(sum,zip(*repeats))),
             zeroRepeat=[sum(n==0 for n in col) for col in zip(*repeats)],
             ledger=digest(trace),models={k:summarize(v) for k,v in rs.items()})
    base=rs['pair']
    out['shuffleExpected']=[round(sum(NULL[n][j] for _,n,_ in base),6) for j in range(4)]
    out['eligibleFive']=sum(n>=5 for _,n,_ in base)
    return out,rs

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    frozen=json.loads((ROOT/'summary139.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==frozen['history'])
    early,a=audit(rows,102,700)
    late,b=audit(rows,700,1254)
    check(late['models']['pair']['hits']==frozen['models']['reserved']['hits'])
    check(early['models']['pair']['hits']==[62,3,0,0])
    total={k:a[k]+b[k] for k in a}
    probs=[NULL[r[1]][2] for r in total['pair']]
    out=dict(history=digest(rows),early=early,late=late,
             pooled={k:summarize(v) for k,v in total.items()},
             fourDelta={k:interval([int(r[0]>=4)-int(s[0]>=4)
                         for r,s in zip(total[k],total['pair'])]) for k in LABELS[1:]},
             shuffleZeroFive=round(1-tail(probs,1),7),
             fairFive=round(len(probs)*5*235/comb(45,6),7))
    # Post-hoc robustness check: shift the refresh schedule by half a block.
    shifted,_=audit(rows,115,1254)
    out['shifted']=shifted
    for e in late['events']:
        t=e['trainedThrough']
        check(e['draw']>t)
        check([i-1 for i in e['ticket']] in layouts(rows[:t])[0][e['model']])
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary140.json').read_text()))
    print(json.dumps(out,indent=2))
