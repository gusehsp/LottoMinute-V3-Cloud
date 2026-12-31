"""V14.4 single-ticket ranking, frozen training split. No future picks."""
from single143 import ROOT,rank,load,digest,check,layouts,interval,Counter,combinations,Path,sys,json
from math import comb
from functools import lru_cache
from pool132 import tail

NAMES=['freq52','freq13','edges','repeat','triples','gap','recent','minFreq','maxFreq']
D=len(NAMES)
def features(gs,past):
    cnt=Counter(i for g in past for i in g[:6])
    freq=Counter(i for g in past[-13:] for i in g[:6])
    pair=Counter(p for g in past for p in combinations(g[:6],2))
    triple=Counter(p for g in past for p in combinations(g[:6],3))
    gap=[next((j for j,g in enumerate(reversed(past)) if i in g[:6]),52) for i in range(45)]
    raw=[]
    for g in gs:
        counts=[cnt[i] for i in g]
        edges=[pair[p] for p in combinations(g,2)]
        raw.append([sum(counts),sum(freq[i] for i in g),sum(edges),sum(x>=2 for x in edges),
                    sum(triple[p] for p in combinations(g,3)),sum(gap[i] for i in g),
                    len(set(g)&set(past[-1][:6])),min(counts),max(counts)])
    return [[5*z-sum(r[j] for r in raw) for j,z in enumerate(row)] for row in raw]

def fit(train,target):
    # Centered data, ridge penalty equal to each column's sum of squares.
    x=[row for block,y in train for row in block]
    y=[target(n) for block,h in train for n in h]
    columns=list(zip(*x))
    a=[[sum(u*v for u,v in zip(c,d)) for d in columns+[y]] for c in columns]
    for j in range(D):
        a[j][j]*=2
    for j in range(D):
        check(a[j][j]>0)
        a[j]=[v/a[j][j] for v in a[j]]
        for i in range(D):
            if i!=j:
                a[i]=[u-a[i][j]*v for u,v in zip(a[i],a[j])]
    return [row[-1] for row in a]

def stats(h):
    return dict(n=len(h),mean=round(sum(h)/len(h),6),
                hits=[sum(x>=k for x in h) for k in (3,4,5,6)])

def audit(rows):
    prev=json.loads((ROOT/'summary143.json').read_text(encoding='utf-8-sig'))
    ref=json.loads((ROOT/'summary142.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==prev['history']==ref['history'])
    @lru_cache(None)
    def get(t):
        return layouts(rows[t-52:t])[0]['five']
    train,log,events,selected=[],[],[],[]
    counts={'13':[],'26':[]}
    targets={'pairs':lambda n:comb(n,2),'direct':lambda n:int(n>=4)}
    keys=['prior',*targets]
    results={k:[] for k in keys}
    for t in range(102,1254):
        if (t-102)%13==0:
            models={'13':get(t),'26':get(t-(t-102)%26)}
            key='13' if sum(counts['13'][-52:])>sum(counts['26'][-52:]) else '26'
            gs=models[key]
        past=rows[t-52:t]
        x=features(gs,past)
        order={'prior':rank(gs,past)}
        log.append([t+1,gs[order['prior'][0]]])
        if t==700:
            check(len(train)==598)
            weights={k:fit(train,f) for k,f in targets.items()}
        if t>=700:
            for k,w in weights.items():
                scores=[sum(u*v for u,v in zip(w,row)) for row in x]
                order[k]=sorted(range(5),key=lambda j:-scores[j])
            selected.append([t+1,[gs[order[k][0]] for k in keys]])
        truth=set(rows[t][:6])
        y=[len(truth&set(g)) for g in gs]
        for k,v in models.items():
            counts[k].append(max(len(truth&set(g)) for g in v))
        if t<700:
            train.append((x,y))
            continue
        for k in keys:
            results[k].append(y[order[k][0]])
        if max(y)>=4:
            j=y.index(max(y))
            events.append(dict(draw=t+1,match=max(y),ranks={k:order[k].index(j)+1 for k in keys}))
    check(digest(log)==prev['ledger'] and len(events)==7)
    p4=sum(comb(6,k)*comb(39,6-k) for k in (4,5,6))/comb(45,6)
    out=dict(history=digest(rows),ledger=digest(selected),training=[103,700],test=[701,1254],
        trainingFour=sum(max(y)>=4 for x,y in train),events=events,models={},
        fairExpected4=554*p4,fairExpected5=554*235/comb(45,6))
    for k,h in results.items():
        m=stats(h)
        m.update(halves=[stats(h[:277]),stats(h[277:])],
            fourTail=tail([p4]*554,m['hits'][1]),conditionalTail=tail([.2]*len(events),m['hits'][1]),
            deltaVsPrior=interval([int(a>=4)-int(b>=4) for a,b in zip(h,results['prior'])]))
        out['models'][k]=m
    return out

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    result=audit(rows)
    if '--verify' in sys.argv:
        check(result==json.loads((ROOT/'summary144.json').read_text()))
    print(json.dumps(result,indent=2))
