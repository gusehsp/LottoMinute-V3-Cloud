"""V16.1 directed offsets. One ticket each round. No prospective generation."""
from gate160 import read,ROOT,load,digest,check,stats,interval,tail
from collections import deque
from math import comb,fsum
from pathlib import Path
import sys,json,random

FAIR=11350/comb(45,6)
ALPHA=.025

def replay(rows):
    previous=None
    window=deque()
    freq=[0]*45
    log=[]
    for r,g in enumerate(rows,1):
        if r>=103:
            check(len(window)==min(104,r-2) and sum(freq)==36*len(window))
            scores=[sum(freq[(i-j)%45] for j in previous) for i in range(45)]
            ids=list(range(45))
            random.Random(16101*10000+r).shuffle(ids)
            ids.sort(key=lambda i:-scores[i])
            ticket=sorted(ids[:6])
            check(len(set(ticket))==6)
        truth=g[:6]
        if r>=103:
            log.append((r,ticket,len(set(ticket).intersection(truth)),g[6] in ticket))
        if previous is not None:
            offsets=[(i-j)%45 for i in truth for j in previous]
            window.append(offsets)
            for d in offsets:
                freq[d]+=1
            if len(window)>104:
                for d in window.popleft():
                    freq[d]-=1
        previous=truth
    return log

def distribution(n,p):
    d=[(1-p)**n]
    for i in range(n):
        d.append(d[-1]*(n-i)/(i+1)*p/(1-p))
    check(abs(fsum(d)-1)<1e-10)
    return d

def paired(w,l):
    return sum(comb(w+l,i) for i in range(l+1))/2**(w+l)

def sensitivity():
    null=distribution(554,FAIR)
    critical=next(k for k in range(555) if fsum(null[k:])<=ALPHA)
    limits=[next(w for w in range(30) if paired(w,1-z)<=ALPHA) for z in (0,1)]
    def power(p):
        # X: early successes, Y: late outside 1019, Z: success at 1019.
        x=distribution(277,p)
        y=distribution(276,p)
        survival=[fsum(y[i:]) for i in range(20)]
        full=fsum(mass*x[i]*survival[max(2-z,critical-z-i,limits[z]-i)]
                  for z,mass in enumerate((1-p,p)) for i in range(1,278))
        fair=fsum(distribution(554,p)[critical:])
        check(0<=full<=fair+1e-10)
        return fair,full
    def minimum(j):
        lo,hi=0.,.1
        for _ in range(40):
            mid=(lo+hi)/2
            if power(mid)[j]>=.8:
                hi=mid
            else:
                lo=mid
        return round(hi/FAIR,5)
    return dict(critical=critical,winsWithoutAndWithOverlap=limits,
                fairPerDraw=FAIR,power={str(m):[round(v,10) for v in power(m*FAIR)]
                for m in (1,1.5,2,3,5,10)},multiplier80=[minimum(j) for j in (0,1)])

def audit(rows):
    plan=read(ROOT/'plan161.json')
    ref=read(ROOT/'summary144.json')
    check(plan['comparison']==[701,1254] and plan['history']==[103,1254])
    check(digest(rows)==ref['history']==read(ROOT/'summary160.json')['history'])
    log=replay(rows)
    check(len(log)==1152)
    for t in (102,106,700,977,1018,1253):
        check(replay(rows[:t]+[list(range(7))])[-1][:2]==log[t-102][:2])
        # Direct recomputation without the sliding window.
        recent=rows[max(0,t-105):t]
        freq=[0]*45
        for u,v in zip(recent,recent[1:]):
            for i in u[:6]:
                for j in v[:6]:
                    freq[(j-i)%45]+=1
        score=[sum(freq[(i-j)%45] for j in recent[-1][:6]) for i in range(45)]
        check(sorted([score[i] for i in log[t-102][1]])==sorted(score)[-6:])
    test=log[598:]
    base=ref['models']['prior']
    prior={e['draw'] for e in ref['events'] if e['ranks']['prior']==1}
    check(prior=={1019} and base['hits'][2]==0)
    event={r for r,g,n,b in test if n>=4}
    w,l=len(event-prior),len(prior-event)
    a=tail([FAIR]*554,len(event))
    b=paired(w,l)
    halves=[stats(test[:277]),stats(test[277:])]
    gate=dict(bothHalves=all(m['hits'][1]>n['hits'][1] for m,n in zip(halves,base['halves'])),
              fair=a<=ALPHA,paired=b<=ALPHA,five=stats(test)['hits'][2]>=base['hits'][2])
    return dict(history=ref['history'],ledger=digest(log),full=stats(log),
                early=stats(log[:598]),comparison=stats(test),halves=halves,
                prior=base['hits'],fairP=a,pairedP=b,wins=w,losses=l,gate=gate,
                decision='review only' if all(gate.values()) else 'retire',
                meanDelta=interval([n-.8 for r,g,n,b in test]),sensitivity=sensitivity())

if __name__=='__main__':
    out=audit(load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254])
    if '--verify' in sys.argv:
        check(out==read(ROOT/'summary161.json'))
    print(json.dumps(out,indent=2))
