"""V13.6: hidden weighted subset experiments and frozen holdout forecasts."""
from bisect import bisect_right
from itertools import accumulate
from math import comb, log2, sqrt
from statistics import mean, stdev
from pathlib import Path
import json, random, sys
from engine130 import load, digest, check, P
from transfer131 import interval
ROOT = Path(__file__).parent
TRAIN,TEST = 700,554
LEVELS = (0,1,3,5,10,20)
CAL,REPS = 2000,1000

def distribution(level):
    # Each subset has mass proportional to (1+level/100)^number_of_hidden_members.
    w = [comb(6,k)*comb(39,6-k)*(100+level)**k*100**(6-k) for k in range(7)]
    return list(accumulate(w))

def simulate(rng,cdf):
    hidden = rng.sample(range(45),6)
    other = sorted(set(range(45))-set(hidden))
    counts = [0]*45
    for t in range(1254):
        if t==TRAIN:
            train = counts.copy()
        k = bisect_right(cdf,rng.randrange(cdf[-1]))
        for i in rng.sample(other,6-k):
            counts[i] += 1
        if k:
            for i in rng.sample(hidden,k):
                counts[i] += 1
    check(sum(train)==4200 and sum(counts)==7524)
    return train,counts,hidden

def dispersion(counts):
    return sum(x*x for x in counts)

def forecast(train):
    # Method of moments shrinkage toward P, estimating signal across numbers.
    variance = sum((x/TRAIN-P)**2 for x in train)/45
    signal = max(0.,(TRAIN*variance-P*(1-P))/(TRAIN-1))
    a = signal/variance if variance else 0.
    q = [P+a*(x/TRAIN-P) for x in train]
    check(0<=a<=1 and abs(sum(q)-6)<1e-9)
    return q,sorted(range(45),key=train.__getitem__,reverse=True)[:6],a

def evaluation(train,total):
    q,top,a = forecast(train)
    held = [n-x for n,x in zip(total,train)]
    delta = sum((v-P)*(v+P-2*y/TEST) for v,y in zip(q,held))/45
    return top,a,delta,sum(held[i] for i in top)/TEST

def estimate(xs):
    m = mean(xs)
    e = 1.96*stdev(xs)/sqrt(len(xs))
    return [round(v,9) for v in (m,m-e,m+e)]

def main(rows):
    rng = random.Random(136000)
    null = distribution(0)
    ref = [[],[]]
    for _ in range(CAL):
        x,y,_ = simulate(rng,null)
        ref[0].append(dispersion(x))
        ref[1].append(dispersion(y))
    # Conservative Monte Carlo p, including ties.
    for a in ref:
        a.sort()
    def pvalue(x,j):
        from bisect import bisect_left
        return (1+CAL-bisect_left(ref[j],dispersion(x)))/(CAL+1)
    out = dict(history=digest(rows),replicates=REPS,calibration=CAL,levels={})
    for level in LEVELS:
        cdf = distribution(level)
        rng = random.Random(136100+level)
        hits = [0,0]
        delta,matched,recovered = [],[],[]
        for _ in range(REPS):
            x,y,h = simulate(rng,cdf)
            for j,v in enumerate((x,y)):
                hits[j] += pvalue(v,j)<=.05
            top,a,d,m = evaluation(x,y)
            delta.append(d)
            matched.append(m)
            recovered.append(len(set(top)&set(h)))
        ek = sum(1-z/cdf[-1] for z in cdf[:-1])
        entropy = log2(cdf[-1]/100**6)-ek*log2(1+level/100)
        out['levels'][str(level)] = dict(detected=hits,hotProbability=round(ek/6,8),
            entropyBits=round(entropy,9),hiddenFound=estimate(recovered),
            brierDelta=estimate(delta),matches=estimate(matched))
    def count(data):
        c = [0]*45
        for g in data:
            for i in g[:6]:
                c[i]+=1
        return c
    x,y = count(rows[:TRAIN]),count(rows)
    top,a,d,m = evaluation(x,y)
    q,_,_ = forecast(x)
    losses,matched = [],[]
    for g in rows[TRAIN:]:
        truth = set(g[:6])
        losses.append(sum((v-int(i in truth))**2 for i,v in enumerate(q))/45-P*(1-P))
        matched.append(len(set(top)&truth))
    check(abs(mean(losses)-d)<1e-10 and abs(mean(matched)-m)<1e-10)
    out['historyTest'] = dict(p=[round(pvalue(x,0),7),round(pvalue(y,1),7)],
        weight=round(a,8),brierDelta=interval(losses),matches=interval(matched),
        hits=[sum(v>=j for v in matched) for j in (3,4,5,6)])
    return out

if __name__=='__main__':
    rows = load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    check(digest(rows)==json.loads((ROOT/'summary135.json').read_text(encoding='utf-8-sig'))['history'])
    out = main(rows)
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary136.json').read_text()))
    print(json.dumps(out,indent=2))
