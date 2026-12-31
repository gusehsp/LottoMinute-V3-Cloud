"""V14.2 replay. No registration changes or future draws."""
from tuples140 import layouts,summarize,ROOT
from engine130 import grade,load,digest,check
from transfer131 import interval
from itertools import combinations
from collections import Counter
from pathlib import Path
import json,sys,random

def pool(gs):
    return set(sum(gs,[]))

def mix(a,b,edges):
    if a==b:
        return a
    # Keep three recent tickets and two slow tickets, minimizing duplicate slots.
    choices=(list(x+y) for x in combinations(a,3) for y in combinations(b,2))
    selected=max(choices,key=lambda gs:len(pool(gs)))
    available=pool(a)|pool(b)
    extras=available-pool(selected)
    used=set()
    result=[]
    for g in selected:
        ticket=[i for i in g if i not in used]
        while len(ticket)<6:
            x=max(sorted(extras),key=lambda j:sum(edges[min(i,j),max(i,j)] for i in ticket))
            ticket.append(x)
            extras.remove(x)
        used.update(ticket)
        result.append(sorted(ticket))
    return result

def replace(gs,excluded,edges,freq,rng=None):
    # Replace at most one slot per ticket; both replacements come from outside both pools.
    ids=sorted(excluded)
    n=min(2,len(ids))
    result=[g.copy() for g in gs]
    if rng:
        q=rng.sample(ids,n)
        slots=[(j,rng.choice(gs[j])) for j in rng.sample(range(5),n)]
    else:
        q=sorted(ids,key=lambda x:-freq[x])[:n]
        def weak(j,x):
            return (sum(edges[min(x,i),max(x,i)] for i in gs[j] if i!=x),freq[x],j,x)
        ranks=sorted(min(weak(j,x) for x in g) for j,g in enumerate(gs))
        slots=[(j,x) for _,_,j,x in ranks[:n]]
    for (j,x),y in zip(slots,q):
        result[j].remove(x)
        result[j].append(y)
        result[j].sort()
    return result

def profile(hist,g):
    freq=Counter(i for r in hist for i in r[:6])
    edges=Counter(p for r in hist for p in combinations(r[:6],2))
    return [sum(freq[i] for i in g),sum(edges[e]>=2 for e in combinations(g,2))]

def audit(rows,get):
    old=json.loads((ROOT/'summary141.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==old['history'])
    names=['13','26','mix','rescue','random1','random2','random3']
    rs={k:[] for k in names}
    trade={k:[0,0] for k in names[3:]}
    rs['selector']=[]
    switches=[]
    event=[]
    logs=[]
    for t in range(102,1254,13):
        a,b=get(t),get(t-(t-102)%26)
        hist=rows[t-52:t]
        freq=Counter(i for g in hist for i in g[:6])
        edges=Counter(p for g in hist for p in combinations(g[:6],2))
        c=mix(a,b,edges)
        outside=set(range(45))-pool(a)-pool(b)
        games={'13':a,'26':b,'mix':c,'rescue':replace(c,outside,edges,freq)}
        for s in range(1,4):
            games['random'+str(s)]=replace(c,outside,edges,freq,random.Random(s*10000+t))
        # Exploratory alternative. Freeze all five games from the model with
        # greater mean best-ticket matches over the previous 52 draws.
        pick='13' if sum(x[0] for x in rs['13'][-52:])>sum(x[0] for x in rs['26'][-52:]) else '26'
        games['selector']=games[pick]
        switches.append([t,pick,a!=b])
        for gs in games.values():
            check(len(gs)==5 and len(pool(gs))==30 and all(len(g)==6 for g in gs))
        logs.append((t,games))
        for r,g in enumerate(rows[t:t+13],t+1):
            truth=set(g[:6])
            for k,gs in games.items():
                x=grade(gs,truth,g[6])
                rs[k].append(x)
                if x[0]>=5:
                    event.append([k,r,x[0],x[2]])
                if k in trade:
                    trade[k][0]+=len((pool(gs)-pool(c))&truth)
                    trade[k][1]+=len((pool(c)-pool(gs))&truth)
    metrics={}
    for k,v in rs.items():
        check(len(v)==1152)
        m=summarize(v)
        if k in ('13','26'):
            check(all(old['periods'][k]['five'][i]==x for i,x in m.items()))
        if k in trade:
            check(m['covered']-metrics['mix']['covered']==trade[k][0]-trade[k][1])
        metrics[k]=dict(**m,early=summarize(v[:598])['hits'],late=summarize(v[598:])['hits'])
    def diff(a,b,fn):
        return interval([fn(i)-fn(j) for i,j in zip(rs[a],rs[b])])
    cases={}
    for key,num in old['eventsByRound'].items():
        r=int(key)
        truth=set(rows[r-1][:6])
        matches=[]
        for t in range(r-26,r):
            gs=get(t)
            for g in gs:
                if len(truth.intersection(g))>=5:
                    matches.append(dict(age=r-t,profile=profile(rows[t-52:t],g),
                                        sixthInPool=truth<=pool(gs),bonus=rows[r-1][6] in g))
        check(len(matches)==num)
        cases[key]=matches
    return dict(choices=switches,history=old['history'],ledger=digest(logs),models=metrics,events=event,
                trade=trade,cases=cases,delta={a+'Minus'+b:dict(
                four=diff(a,b,lambda x:int(x[0]>=4)),coverage=diff(a,b,lambda x:x[1]))
                for a,b in [('mix','26'),('mix','13'),('rescue','mix'),('selector','26')]})

if __name__=='__main__':
    from functools import lru_cache
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    @lru_cache(None)
    def get(t):
        return layouts(rows[t-52:t])[0]['five']
    result=audit(rows,get)
    if '--verify' in sys.argv:
        check(result==json.loads((ROOT/'summary142.json').read_text()))
    print(json.dumps(result,indent=2))
