"""V13.3 retrospective stratification and within-pool allocation."""
from math import comb
from pathlib import Path
from itertools import combinations
import json, random, sys
from pool132 import SEEDS, report, tail
from engine130 import load, check, digest, grade, group
from transfer131 import interval

ROOT = Path(__file__).parent

def proportional(order, bands, rng):
    # Systematic rounding: each stratum gets floor or ceil of 2/3 of size.
    offset = rng.randrange(3)
    chosen = set()
    for k in range(4):
        ids = [i for i in order if bands[i]==k]
        n,offset = divmod(2*len(ids)+offset,3)
        chosen.update(ids[:n])
    check(len(chosen)==30)
    return [i for i in order if i in chosen]

def allocate(pool, pairs, freq, rng):
    # Compare sorted layout and 24 random layouts using only past pair counts.
    def score(gs):
        return sum(43*pairs[i][j]-5*(freq[i]+freq[j])
                   for g in gs for i,j in combinations(g,2))
    layouts = [group(pool)]+[group(rng.sample(pool,30)) for _ in range(24)]
    return max(layouts,key=score)

def run(rows,seed,old,all_scores):
    past,weights = [],[0]*12
    pairs = [[0]*45 for _ in range(45)]
    freq = [0]*45
    rs = {name:[] for name in ('old','quota','pair','uniform')}
    strata = [[0]*6 for _ in range(4)]
    for t in range(1,1255):
        if t>=701:
            key = seed*10000+t
            order = list(range(45))
            random.Random(key).shuffle(order)
            games = {'uniform':group(order[:30])}
            bands = [min(3,sum(i in draw for draw in past)) for i in range(45)]
            score = [sum(w for w,draw in zip(weights,past) if i in draw) for i in range(45)]
            order.sort(key=score.__getitem__,reverse=True)
            pool = proportional(order,bands,random.Random(key+700000000))
            games.update(old=group(order[:30]),quota=group(pool),
                         pair=allocate(pool,pairs,freq,random.Random(key+800000000)))
            check(set(sum(games['pair'],[]))==set(pool))
        g = rows[t-1]
        truth = set(g[:6])
        if t>=701:
            for name,gs in games.items():
                check(len(set(sum(gs,[])))==30)
                rs[name].append(grade(gs,truth,g[6]))
            for i,k in enumerate(bands):
                a = strata[k]
                for j,ids in enumerate((order,order[:30],pool)):
                    a[j] += i in ids
                    a[j+3] += i in ids and i in truth
        for i,j in combinations(sorted(truth),2):
            pairs[i][j] += 1
        for i in truth:
            freq[i] += 1
        for i,draw in enumerate(past):
            weights[i] += 5*len(draw & truth)-4
        past = [truth]+past[:11]
    all_scores.append(rs)
    results = {k:report(v) for k,v in rs.items()}
    check(results['old']==old['models'][f'rank{seed}'])
    check(results['quota']['hist']==results['pair']['hist'])
    check(sum(a[5] for a in strata)==results['quota']['covered'])
    delta = [a[1]-b[1] for a,b in zip(rs['quota'],rs['old'])]
    both = [(a[1]==6,b[1]==6) for a,b in zip(rs['quota'],rs['old'])]
    return dict(models=results,strata=strata,coverageDelta=interval(delta),
                sixGained=sum(a and not b for a,b in both),
                sixLost=sum(b and not a for a,b in both),
                sixTail=tail([comb(30,6)/comb(45,6)]*554,results['quota']['hist'][6]))

if __name__=='__main__':
    rows = load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    old = json.loads((ROOT/'summary132.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==old['history'])
    out = dict(window=[701,1254],history=digest(rows),expectedSix=554*comb(30,6)/comb(45,6))
    scores = []
    for s in SEEDS:
        out[str(s)] = run(rows,s,old,scores)
    # Keep each round's three seed outcomes together during block resampling.
    def paired(a,b,measure):
        def value(r,k,t):
            return 4 if k=='expectation' else measure(r[k][t])
        return interval([sum(value(r,a,t)-value(r,b,t) for r in scores)/len(scores)
                         for t in range(554)])
    out['paired'] = dict(
        covered=paired('quota','old',lambda v:v[1]),
        versusFour=paired('quota','expectation',lambda v:v[1]),
        six=paired('quota','old',lambda v:v[1]==6),
        four=paired('quota','old',lambda v:v[0]>=4),
        layoutFour=paired('pair','quota',lambda v:v[0]>=4))
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary133.json').read_text()))
    print(json.dumps(out,indent=2))
