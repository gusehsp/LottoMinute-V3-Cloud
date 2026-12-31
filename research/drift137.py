"""V13.7: pre-specified midpoint drift and pair dependence tests."""
from itertools import combinations
from bisect import bisect_left,bisect_right
from statistics import mean
from pathlib import Path
import json,random,sys
from engine130 import load,digest,check,P
from bias136 import distribution
from transfer131 import interval

ROOT = Path(__file__).parent
IDS = list(range(45))
PAIRS = list(combinations(IDS,2))
INDEX = {p:i for i,p in enumerate(PAIRS)}
Q = 15/990
CAL,REPS = 1000,400
SCENARIOS = ('null','switch20','pair20','pair200')

def generate(rng,scenario):
    if scenario=='switch20':
        cdf = distribution(20)
        h = rng.sample(IDS,12)
        for hot in (h[:6],h[6:]):
            other = sorted(set(IDS)-set(hot))
            for _ in range(627):
                k = bisect_right(cdf,rng.randrange(cdf[-1]))
                yield sorted(rng.sample(hot,k)+rng.sample(other,6-k))
        return
    level = {'null':0,'pair20':20,'pair200':200}[scenario]
    a,b,c,d = rng.sample(IDS,4)
    hidden = {a,b,c,d}
    for _ in range(1254):
        draw = rng.sample(IDS,6)
        if level and len(hidden.intersection(draw))==2:
            # Conditional matching weights (100+level):100:100.
            r = rng.randrange(300+level)
            pairs = ((a,b),(c,d)) if r<100+level else (
                    ((a,c),(b,d)) if r<200+level else ((a,d),(b,c)))
            draw = [i for i in draw if i not in hidden]+list(rng.choice(pairs))
        yield sorted(draw)

def stats(rows):
    change = [0]*45
    freq = [0]*45
    pair = [0]*990
    for t,g in enumerate(rows):
        sign = 1 if t<627 else -1
        for i in g:
            change[i] += sign
            freq[i] += 1
        for ij in combinations(g,2):
            pair[INDEX[ij]] += 1
    check(sum(freq)==7524 and sum(pair)==18810 and sum(change)==0)
    # Remove linear effect of both individual counts, constant omitted.
    return sum(v*v for v in change),max(43*z-5*(freq[i]+freq[j])
                                           for z,(i,j) in zip(pair,PAIRS))

def test(rows):
    rng = random.Random(137000)
    ref = [sorted(v) for v in zip(*(stats(generate(rng,'null')) for _ in range(CAL)))]
    def pvalues(data):
        a,b = [(1+CAL-bisect_left(r,v))/(CAL+1) for r,v in zip(ref,stats(data))]
        return [a,b,min(1.,2*min(a,b))]
    results = {}
    for k,name in enumerate(SCENARIOS):
        rng = random.Random(137001+k)
        outcomes = [pvalues(generate(rng,name)) for _ in range(REPS)]
        results[name] = [sum(p<=.05 for p in ps) for ps in zip(*outcomes)]
        print(name,results[name],file=sys.stderr,flush=True)
    return dict(p=[round(p,7) for p in pvalues(rows)],detected=results)

def forecast(rows):
    # Predict all 990 binary pair outcomes before each draw.
    recent = [0]*45
    counts = [0]*990
    losses = {k:[] for k in ('recent','pair','average')}
    best = {k:[] for k in losses}
    for t,g in enumerate(rows):
        if t>=700:
            check(sum(recent)==1200 and sum(counts)==15*t)
            a = [Q+.05*5/43*((recent[i]+recent[j])/200-2*P) for i,j in PAIRS]
            b = [Q+.05*(z/t-Q) for z in counts]
            scores = dict(recent=a,pair=b,average=[(u+v)/2 for u,v in zip(a,b)])
            top = {k:max(range(990),key=v.__getitem__) for k,v in scores.items()}
        actual = [INDEX[ij] for ij in combinations(g,2)]
        if t>=700:
            for k,v in scores.items():
                check(min(v)>=0 and max(v)<=1 and abs(sum(v)-15)<1e-9)
                loss = (sum(x*x for x in v)-2*sum(v[j] for j in actual)+15)/990
                losses[k].append(loss-Q*(1-Q))
                best[k].append(int(top[k] in actual))
        for i in g:
            recent[i]+=1
        if t>=200:
            for i in rows[t-200]:
                recent[i]-=1
        for j in actual:
            counts[j]+=1
    return {k:dict(delta=interval(v),topHits=sum(best[k]),
                   halves=[round(mean(part),10) for part in (v[:277],v[277:])])
            for k,v in losses.items()}

if __name__=='__main__':
    data = load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    check(digest(data)==json.loads((ROOT/'summary136.json').read_text(encoding='utf-8-sig'))['history'])
    rows = [g[:6] for g in data]
    out = dict(history=digest(data),calibration=CAL,replicates=REPS,
               forecast=forecast(rows),detectors=test(rows))
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary137.json').read_text()))
    print(json.dumps(out,indent=2))
