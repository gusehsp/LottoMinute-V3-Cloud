"""V14.7: sequential, normalized six-subset mixture. Historical data only."""
import json, random, sys
from pathlib import Path
from math import comb,prod,exp,log2
from itertools import combinations
from engine130 import load,digest,check,P
from transfer131 import interval
from pool132 import tail

ROOT=Path(__file__).parent
N=range(45)
TOTAL=comb(45,6)
LABELS=('fair','long','recent','rise','fall','transition')
SEEDS=(14701,14702,14703)

def normalize(w,k=6):
    # Coefficients of product(1+w_i*z). Remove each factor for its marginal.
    e=[1.]+[0.]*k
    for x in w:
        for j in range(k,0,-1):
            e[j]+=x*e[j-1]
    marg=[]
    for x in w:
        v=1.
        for j in range(1,k):
            v=e[j]-x*v
        marg.append(x*v/e[k])
    check(abs(sum(marg)-k)<1e-9 and all(0<x<1 for x in marg))
    return e[k],marg

def unit():
    w=[.91,1.01,.95,1.2,.87,1.13,1.04,1.08]
    z,m=normalize(w)
    a=[(g,prod(w[i] for i in g)) for g in combinations(range(len(w)),6)]
    check(abs(z-sum(x for g,x in a))<1e-9)
    check(all(abs(m[i]-sum(x for g,x in a if i in g)/z)<1e-9 for i in range(len(w))))
    check(normalize([1.]*45)[0]==TOTAL)

def forecasts(rows):
    counts=[0]*45
    recent=[0]*45
    trans=[[0]*45 for i in N]
    base=[0]*45
    prev=[]
    mix=[1/len(LABELS)]*len(LABELS)
    for t,g in enumerate(rows):
        if t>=102:
            check(sum(counts)==6*t and sum(recent)==312 and sum(base)==6*(t-1))
            delta=[recent[i]/52-counts[i]/t for i in N]
            signals=[[0.]*45,[counts[i]/t-P for i in N],
                     [recent[i]/52-P for i in N],delta,[-x for x in delta],
                     [sum((trans[j][i]+6)/(base[j]+45) for j in prev)/6-counts[i]/t for i in N]]
            ws=[[exp(2*x) for x in v] for v in signals]
            params=[normalize(w) for w in ws]
            m=[p[1] for p in params]
            avg=[sum(a*v[i] for a,v in zip(mix,m)) for i in N]
            check(abs(sum(avg)-6)<1e-9)
            marg=m+[avg]
            ranking=[[round(x,12) for x in v] for v in marg]
            picks=[]
            for seed in SEEDS:
                order=list(N)
                random.Random(seed*10000+t).shuffle(order)
                picks.append([sorted(sorted(order,key=v.__getitem__,reverse=True)[:6]) for v in ranking])
            # First access to the current label is after all forecasts.
            truth=set(g[:6])
            ratios=[TOTAL*prod(w[i] for i in g[:6])/z for w,(z,_) in zip(ws,params)]
            likelihood=sum(a*r for a,r in zip(mix,ratios))
            loss=[sum((v[i]-int(i in truth))**2 for i in N)/45-P*(1-P) for v in marg]
            hits=[[len(truth.intersection(ticket)) for ticket in games] for games in picks]
            yield (t+1,picks,hits,[log2(r) for r in ratios+[likelihood]],loss,mix)
            mix=[.98*a*r/likelihood+.02/len(LABELS) for a,r in zip(mix,ratios)]
            check(abs(sum(mix)-1)<1e-10)
        for j in prev:
            base[j]+=1
            for i in g[:6]:
                trans[j][i]+=1
        for i in g[:6]:
            counts[i]+=1
            recent[i]+=1
        if t>=52:
            for i in rows[t-52][:6]:
                recent[i]-=1
        prev=g[:6]

def report(records):
    out={}
    p4=11350/TOTAL
    for j,name in enumerate(LABELS+('mix',)):
        bits=[r[3][j] for r in records]
        cumulative=peak=0.
        for v in bits:
            cumulative+=v
            peak=max(peak,cumulative)
        metrics=[]
        for s in range(3):
            h=[r[2][s][j] for r in records]
            metrics.append(dict(mean=round(sum(h)/len(h),6),
                 hits=[sum(n>=k for n in h) for k in (3,4,5,6)],
                 events=[r[0] for r,n in zip(records,h) if n>=4]))
        out[name]=dict(bits=round(cumulative,7),peakBits=round(peak,7),seeds=metrics,
            brierDelta=round(sum(r[4][j] for r in records)/len(records),10))
        if name=='mix':
            out[name].update(fourTail=tail([p4]*len(records),metrics[0]['hits'][1]),
                brierCI=interval([r[4][j] for r in records]),
                weights=[round(sum(r[5][u] for r in records)/len(records),6) for u in range(len(LABELS))])
    return out

if __name__=='__main__':
    unit()
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    old=json.loads((ROOT/'summary146.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==old['history'])
    records=list(forecasts(rows))
    check(len(records)==1152)
    altered=rows[:700]+[list(range(7))]
    check([r[1] for r in forecasts(altered)]==[r[1] for r in records[:599]])
    out=dict(history=digest(rows),ledger=digest([r[1] for r in records]),seeds=SEEDS,
             early=report(records[:598]),late=report(records[598:]),full=report(records))
    # Describe concentration without refitting or selecting a different predictor.
    bits=[v[3][-1] for v in records]
    out['sensitivity']=dict(
        quarterBits=[round(sum(bits[i:i+288]),7) for i in range(0,len(bits),288)],
        netWithoutFiveLargest=round(sum(sorted(bits)[:-5]),7),
        aboveUniform=sum(b>0 for b in bits),
        fairEvents=[[r[0],r[2][0][0],[i+1 for i in r[1][0][0]],rows[r[0]-1][6] in r[1][0][0]]
                        for r in records if r[2][0][0]>=5])
    out=json.loads(json.dumps(out))
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary147.json').read_text()))
    print(json.dumps(out,indent=2))
