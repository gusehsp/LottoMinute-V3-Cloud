"""V14.1 fixed rules, varying forecast vintage. Python 3.13."""
from tuples140 import layouts,summarize,ROOT,LABELS
from engine130 import load,check,digest,grade
from transfer131 import interval
from collections import Counter
import sys,json
from pathlib import Path

START=102
def evaluate(rows,bank):
    ref=json.loads((ROOT/'summary140.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==ref['history'] and len(bank)==1152)
    def replay(period,label,offset=0,begin=START):
        rs=[]
        events=[]
        for t in range(begin,len(rows)):
            u=t-(t-START-offset)%period
            check(START<=u<=t)
            g=rows[t]
            truth=set(g[:6])
            gs=bank[u][label]
            r=grade(gs,truth,g[6])
            rs.append(r)
            if r[0]>=5:
                events.append([t+1,u,r[0],r[2]])
        return rs,events
    def details(rs,events):
        return dict(**summarize(rs),early=summarize(rs[:598])['hits'],
                    late=summarize(rs[598:])['hits'],events=events,
                    insufficient=sum(n<5 for h,n,b in rs),
                    split=sum(n>=5 and h<5 for h,n,b in rs),
                    fourByPool=[sum(h==4 and n==k for h,n,b in rs) for k in (4,5,6)])
    out=dict(history=ref['history'],ledger=digest(list(bank.items())),periods={})
    for d in (1,2,4,13,26):
        models={}
        for label in LABELS:
            rs,events=replay(d,label)
            if d==26:
                check(summarize(rs)==ref['pooled'][label])
            models[label]=details(rs,events)
        out['periods'][str(d)]=models
    daily=replay(1,'five')[0]
    fixed=replay(26,'five')[0]
    out['dailyMinus26']={k:interval([func(x)-func(y) for x,y in zip(daily,fixed)])
        for k,func in [('four',lambda r:int(r[0]>=4)),('coverage',lambda r:r[1]),
                       ('three',lambda r:int(r[0]>=3))]}
    # For each start offset, skip the initial incomplete cycle in all comparisons.
    shifted=[]
    events=Counter()
    for offset in range(26):
        rs,ev=replay(26,'five',offset,127)
        shifted.append(summarize(rs)['hits'])
        events.update(e[0] for e in ev)
    out['offsetHits']=shifted
    out['eventsByRound']={str(k):v for k,v in sorted(events.items())}
    g=rows[1112]
    truth=set(g[:6])
    out['round1113']={}
    for u in range(1087,1113):
        m=bank[u]
        out['round1113'][str(u)]=dict(
            missed=sorted(i+1 for i in truth-set(sum(m['five'],[]))),
            best={k:grade(m[k],truth,g[6])[0] for k in LABELS})
    z=bank[1090]
    check(out['round1113']['1090']['missed']==[44])
    out['case']={k:[[i+1 for i in g] for g in z[k]] for k in ('pair','five')}
    return out

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    bank={t:layouts(rows[t-52:t])[0] for t in range(START,len(rows))}
    result=evaluate(rows,bank)
    if '--verify' in sys.argv:
        check(result==json.loads((ROOT/'summary141.json').read_text()))
    print(json.dumps(result,indent=2))
