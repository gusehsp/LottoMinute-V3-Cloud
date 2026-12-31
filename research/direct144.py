"""Exploratory comparison: learn number scores instead of ranking five tickets."""
from rank144 import *

def vectors(past):
    f=Counter(i for g in past for i in g[:6])
    r=Counter(i for g in past[-13:] for i in g[:6])
    z=Counter(i for g in past[-4:] for i in g[:6])
    pairs=Counter(p for g in past for p in combinations(g[:6],2))
    ids=range(45)
    x=[]
    for i in ids:
        gap=next((j for j,g in enumerate(reversed(past)) if i in g[:6]),52)
        edges=[pairs[min(i,j),max(i,j)] for j in ids if i!=j]
        prev=sum(pairs[min(i,j),max(i,j)] for j in past[-1][:6] if j!=i)
        x.append([f[i],r[i],z[i],gap,int(i in past[-1][:6]),prev,
                  sum(e>=2 for e in edges),max(edges),sum(e*e for e in edges)])
    totals=list(map(sum,zip(*x)))
    return [[45*v-totals[j] for j,v in enumerate(row)] for row in x]

def replay(rows):
    ref=json.loads((ROOT/'summary144.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==ref['history'])
    train,h,log,events=[],[],[],[]
    for t in range(102,1254):
        x=vectors(rows[t-52:t])
        if t==700:
            w=fit(train,int)
        if t>=700:
            scores=[sum(u*v for u,v in zip(w,row)) for row in x]
            game=sorted(range(45),key=lambda i:-scores[i])[:6]
            log.append(game)
        truth=set(rows[t][:6])
        if t<700:
            train.append((x,[int(i in truth) for i in range(45)]))
        else:
            h.append(len(truth.intersection(game)))
            if h[-1]>=4:
                events.append([t+1,h[-1],rows[t][6] in game])
    return dict(stats=stats(h),events=events,ledger=digest(log),meanDelta=interval([v-.8 for v in h]))

if __name__=='__main__':
    print(json.dumps(replay(load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254])))
