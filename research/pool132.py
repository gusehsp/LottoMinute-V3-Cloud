"""V13.2: retrospective pool selection and conditional layout audit."""
from math import comb
from itertools import product
from pathlib import Path
import csv, json, random, sys
from engine130 import check, digest, load, initial, predict, learn, group, grade
from transfer131 import interval

ROOT = Path(__file__).parent
SEEDS = (13001,13002,13003)
K = (3,4,5,6)

def decode(s):
    ids = [int(s[i:i+2])-1 for i in range(0,len(s),2)]
    check(len(ids)==len(set(ids))==30 and min(ids)>=0 and max(ids)<45)
    return group(ids)

def layout_null(n):
    # Uniform placement of n winning positions in 5 disjoint groups of 6.
    counts = [0]*7
    for a in product(range(n+1),repeat=5):
        if sum(a)!=n:
            continue
        w = 1
        for x in a:
            w *= comb(6,x)
        counts[max(a)] += w
    check(sum(counts)==comb(30,n))
    return [sum(counts[k:])/sum(counts) for k in K]

NULL = [layout_null(n) for n in range(7)]
def tail(ps,observed):
    # Exact one-sided Poisson-binomial tail under independent reshuffling.
    dist = [1.]
    for p in ps:
        if not p:
            continue
        dist.append(0.)
        for i in range(len(dist)-1,0,-1):
            dist[i] = (1-p)*dist[i]+p*dist[i-1]
        dist[0] *= 1-p
    return round(sum(dist[observed:]),7)

def report(rs):
    ns = [v[1] for v in rs]
    hits = [sum(v[0]>=k for v in rs) for k in K]
    ps = [[NULL[n][j] for n in ns] for j in range(4)]
    return dict(covered=sum(ns),mean=round(sum(ns)/len(ns),6),
                halves=[sum(ns[:277]),sum(ns[277:])],hist=[ns.count(i) for i in range(7)],
                hits=hits,top2=sum(v[2] for v in rs),
                shuffleExpected=[round(sum(p),5) for p in ps],
                shuffleTail=[tail(p,h) for p,h in zip(ps,hits)])

def run(rows,ledger):
    # Online pooled lag model. Weight = prior excess overlap at lag 1..12.
    weights = [0]*12
    past = []
    off = initial()
    records = {key:[] for key in ['v130','control']+[
        f'{name}{s}' for s in SEEDS for name in ('rank','random')]}
    strata = [[0]*5 for _ in range(4)]
    common = saved = lost = recovered = overlap = 0
    for t in range(1,1255):
        b,e = predict(off,13001)
        games = {}
        if t>=701:
            games['v130'] = decode(ledger[t]['research'])
            games['control'] = decode(ledger[t]['random'])
            scores = [0]*45
            for w,draw in zip(weights,past):
                for i in draw:
                    scores[i] += w
            for s in SEEDS:
                order = list(range(45))
                random.Random(s*10000+t).shuffle(order)
                order.sort(key=scores.__getitem__,reverse=True)
                games[f'rank{s}'] = group(order[:30])
                games[f'random{s}'] = group(random.Random(500000000+s*10000+t).sample(order[:30],30))
                check(set(sum(games[f'rank{s}'],[]))==set(sum(games[f'random{s}'],[])))
        g = rows[t-1]
        truth = set(g[:6])
        if games:
            for key,gs in games.items():
                records[key].append(grade(gs,truth,g[6]))
            a = set(sum(games['v130'],[]))
            c = set(sum(games['rank13001'],[]))
            excluded = set(range(45))-a-set(sum(b['games'],[]))
            missed = truth & excluded
            for num in range(45):
                bucket = strata[min(3,sum(num in draw for draw in past))]
                bucket[0] += 1
                bucket[1] += num in truth
                bucket[2] += num in excluded
                bucket[3] += num in missed
                bucket[4] += num in missed and num in c
            common += len(missed)
            saved += len(missed & c)
            recovered += len((truth-a)&c)
            lost += len((truth-c)&a)
            overlap += len(a&c)
        learn(off,g,b,e,0)
        for i,draw in enumerate(past):
            weights[i] += 5*len(draw & truth)-4
        past = [truth]+past[:11]
    results = {key:report(rs) for key,rs in records.items()}
    check(common==1126 and results['v130']['covered']==2191)
    check(results['rank13001']['covered']==2191+recovered-lost)
    check(sum(x[3] for x in strata)==common and sum(x[4] for x in strata)==saved)
    check(sum(x[1] for x in strata)==554*6)
    delta = {}
    for name,base in [('rank13001','v130'),('rank13001','uniform'),('v130','uniform')]:
        delta[name+'Minus'+base] = interval([v[1]-(4 if base=='uniform' else records[base][j][1])
                                             for j,v in enumerate(records[name])])
    return dict(history=digest(rows),window=[701,1254],models=results,delta=delta,
                strata=strata,common=common,saved=saved,recovered=recovered,lost=lost,overlap=overlap)

if __name__=='__main__':
    rows = load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    ledger = {}
    for path in (ROOT/'v13').glob('ledger_*.csv'):
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                t = int(r['round'])
                check(t not in ledger)
                ledger[t] = r
    out = run(rows,ledger)
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary132.json').read_text()))
    print(json.dumps(out,indent=2))
