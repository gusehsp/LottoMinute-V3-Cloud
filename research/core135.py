"""V13.5 online calibration and exact common-core portfolio audit."""
from math import comb
from statistics import mean
from pathlib import Path
from functools import lru_cache
import json,random,sys
from engine130 import P,check,digest,load,grade
from transfer131 import interval
from pool132 import SEEDS,report

ROOT = Path(__file__).parent

def layout(order,c):
    m = 6-c
    return [sorted(order[:c]+order[c+i*m:c+(i+1)*m]) for i in range(5)]

def exact(c):
    # Enumerate winners in core, five disjoint wings and unused positions.
    m = 6-c
    unused = 45-c-5*m
    @lru_cache(None)
    def ways(n,left,limit):
        if n==0:
            return comb(unused,left)
        return sum(comb(m,j)*ways(n-1,left-j,limit)
                   for j in range(min(m,left,limit)+1))
    total = comb(45,6)
    def at_least(k):
        bad = sum(comb(c,x)*ways(5,6-x,k-1-x) for x in range(c+1))
        return total-bad
    check(at_least(7)==0 and at_least(6)==5)
    hits = [at_least(k) for k in (3,4,5,6)]
    if c<=3:
        check(hits[2]==5*235)
    return dict(distinct=45-unused,favourable=hits,expected=[round(554*v/total,7) for v in hits],
                allSixExpected=round(554*comb(45-unused,6)/total,7))

def replay(rows,frozen):
    trans = [[0]*45 for _ in range(45)]
    n = [0]*45
    prev = []
    xy = xx = 0.
    losses,alpha = [],[]
    records = {(s,k,c):[] for s in SEEDS for k in ('rank','random') for c in range(6)}
    coverage = {key:0 for key in records}
    for t in range(1,1255):
        score = [sum((trans[j][i]+6)/(n[j]+45) for j in prev) for i in range(45)]
        raw = [v/6 for v in score] if prev else [P]*45
        w = max(0.,min(1.,xy/xx)) if xx>1e-12 else 0.
        calibrated = [P+w*(v-P) for v in raw]
        check(abs(sum(calibrated)-6)<1e-9 and all(0<=v<=1 for v in calibrated))
        if t>=701:
            games = {}
            for s in SEEDS:
                for label,offset in [('rank',900000000),('random',0)]:
                    order = list(range(45))
                    random.Random(offset+s*10000+t).shuffle(order)
                    if label=='rank':
                        order.sort(key=score.__getitem__,reverse=True)
                    for c in range(6):
                        games[s,label,c] = layout(order,c)
        g = rows[t-1]
        truth = set(g[:6])
        if t>=701:
            alpha.append(w)
            def loss(q):
                return sum((v-int(i in truth))**2 for i,v in enumerate(q))/45
            losses.append((loss(raw),loss(calibrated),P*(1-P)))
            for key,gs in games.items():
                pool = set(sum(gs,[]))
                check(len(pool)==30-4*key[2] and all(len(set(game))==6 for game in gs))
                coverage[key] += truth<=pool
                records[key].append(grade(gs,truth,g[6]))
        for i,v in enumerate(raw):
            xy += (v-P)*(int(i in truth)-P)
            xx += (v-P)**2
        for j in prev:
            n[j] += 1
            for i in truth:
                trans[j][i] += 1
        prev = sorted(truth)
    result = {}
    for (s,k,c),rs in records.items():
        if c==0:
            old = frozen[str(s)]['models']['transition' if k=='rank' else 'uniform']
            check(all(old[a]==b for a,b in report(rs).items()))
        result[f'{s}_{k}_{c}'] = dict(allSix=coverage[s,k,c],
            hits=[sum(h>=j for h,_,_ in rs) for j in (3,4,5,6)],top2=sum(r[2] for r in rs))
    def delta(i,j):
        return interval([v[i]-v[j] for v in losses])
    return dict(history=digest(rows),window=[701,1254],models=result,
                exact={str(c):exact(c) for c in range(6)},
                brier=[round(mean(v),10) for v in zip(*losses)],
                meanWeight=round(mean(alpha),7),zeroWeight=alpha.count(0.),
                calibratedMinusRaw=delta(1,0),calibratedMinusUniform=delta(1,2))

if __name__=='__main__':
    rows = load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    old = json.loads((ROOT/'summary134.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==old['history'])
    out = replay(rows,old)
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary135.json').read_text()))
    print(json.dumps(out,indent=2))
