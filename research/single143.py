"""V14.3 one-ticket rank audit. Standalone shadow prediction, no settlement."""
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path
from functools import lru_cache
import sys,json,random
from engine130 import load,check,digest,grade
from tuples140 import layouts,ROOT
from transfer131 import interval
from pool132 import tail

def rank(gs,past):
    cnt=Counter(i for g in past for i in g[:6])
    edges=Counter(p for g in past for p in combinations(g[:6],2))
    def score(j):
        g=gs[j]
        return sum(edges[p]>=2 for p in combinations(g,2)),sum(cnt[i] for i in g)
    return sorted(range(5),key=score,reverse=True)

def report(h):
    return dict(mean=round(sum(h)/len(h),6),
                hits=[sum(x>=k for x in h) for k in (3,4,5,6)],
                early4=sum(x>=4 for x in h[:598]),late4=sum(x>=4 for x in h[598:]))

def replay(rows):
    ref=json.loads((ROOT/'summary142.json').read_text(encoding='utf-8-sig'))
    check(digest(rows[:1254])==ref['history'] and len(rows)==1256)
    @lru_cache(None)
    def layout(t):
        return layouts(rows[t-52:t])[0]['five']
    best={'13':[],'26':[],'selector':[]}
    ranked={k:[[] for _ in range(5)] for k in best}
    fixed=[]
    control=[[] for _ in range(3)]
    events=[]
    log=[]
    top2=0
    choices=[]
    for t in range(102,1257):
        if (t-102)%13==0:
            a,b=layout(t),layout(t-(t-102)%26)
            label='13' if sum(best['13'][-52:])>sum(best['26'][-52:]) else '26'
            choices.append([t,label,a!=b])
            gs={'13':a,'26':b,'selector':a if label=='13' else b}
        idx={name:rank(games,rows[t-52:t]) for name,games in gs.items()}
        chosen=gs['selector'][idx['selector'][0]]
        if t==1256:
            shadow=dict(round=1257,historyThrough=1256,historyHash=digest(rows),
                        sourcePeriod=label,position=idx['selector'][0]+1,
                        single=[x+1 for x in chosen],virtualOnly=True,spendKRW=0,
                        status='exploratory only; original registration unchanged')
            break
        if t>=1254:
            continue
        log.append([t+1,chosen])
        g=rows[t]
        truth=set(g[:6])
        for name,games in gs.items():
            check(len(set(sum(games,[])))==30)
            hits=[len(set(games[j])&truth) for j in idx[name]]
            best[name].append(max(hits))
            for r,h in enumerate(hits):
                ranked[name][r].append(h)
            if max(hits)>=5:
                events.append([name,t+1,hits.index(max(hits))+1,hits])
        top2+=grade([chosen],truth,g[6])[2]
        fixed.append(len(set(gs['selector'][0])&truth))
        for j,h in enumerate(control):
            pick=random.Random((14301+j)*10000+t).randrange(5)
            h.append(len(set(gs['selector'][pick])&truth))
    check(choices==ref['choices'])
    for name,h in best.items():
        check(report(h)['hits']==ref['models'][name]['hits'])
    one=ranked['selector'][0]
    p4=sum(comb(6,k)*comb(39,6-k) for k in (4,5,6))/comb(45,6)
    p5=235/comb(45,6)
    return dict(history=ref['history'],ledger=digest(log),n=len(one),
        byRank={k:[report(h) for h in v] for k,v in ranked.items()},
        bestOfFive={k:report(h) for k,h in best.items()},top2=top2,
        fixedFirst=report(fixed),randomWithinFive=[report(h) for h in control],
        expected4=len(one)*p4,expected5=len(one)*p5,
        tail4=tail([p4]*len(one),sum(x>=4 for x in one)),
        meanDelta=interval([x-.8 for x in one]),
        vsRandomPosition=interval([int(x>=4)-int(y>=4)/5 for x,y in zip(one,best['selector'])]),
        events=events,shadow=shadow)

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))
    result=replay(rows)
    if '--verify' in sys.argv:
        check(result==json.loads((ROOT/'summary143.json').read_text()))
    print(json.dumps(result,indent=2))
