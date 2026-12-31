"""V15.0: one-ticket benchmark and two-draw nearest-neighbour replay."""
import csv,json,random,sys
from pathlib import Path
from collections import Counter
from math import comb
from engine130 import load,digest,check
from pool132 import tail
from transfer131 import interval

ROOT=Path(__file__).parent
SEEDS=(15001,15002,15003)
def read(v):
    return json.loads((ROOT/f'summary{v}.json').read_text(encoding='utf-8-sig'))

def archived():
    def decode(x):
        g=[int(x[i:i+2])-1 for i in range(0,12,2)]
        check(len(set(g))==6 and min(g)>=0 and max(g)<45)
        return g
    with (ROOT/'first71_150.csv').open(encoding='utf-8-sig') as f:
        a={int(x['round']):decode(x['first']) for x in csv.DictReader(f)}
    b={}
    for path in (ROOT/'v13').glob('ledger_*.csv'):
        with path.open(encoding='utf-8-sig') as f:
            for x in csv.DictReader(f):
                t=int(x['round'])
                if 701<=t<=1254:
                    check(t not in b)
                    b[t]=decode(x['research'])
    check(set(a)==set(b)==set(range(701,1255)))
    return a,b

def predict(masks,rows,t,seed):
    # Use only past successor draws. Avoid overlap with the current two-draw query.
    def similarity(i):
        return 2*(masks[t-1]&masks[i-1]).bit_count()+(masks[t-2]&masks[i-2]).bit_count()
    nearest=sorted(range(2,t-2),key=lambda i:(similarity(i),i),reverse=True)[:32]
    check(len(nearest)==32 and max(nearest)<t-2)
    c=Counter(x for i in nearest for x in rows[i][:6])
    ids=list(range(45))
    random.Random(seed*10000+t).shuffle(ids)
    return sorted(sorted(ids,key=lambda i:-c[i])[:6]),sorted(ids[:6])

def report(h):
    return [sum(x>=k for x in h) for k in (3,4,5,6)]

def run(rows):
    old=read(149)
    check(digest(rows)==old['history']==read(144)['history']==read(146)['history'])
    a,b=archived()
    masks=[sum(1<<i for i in g[:6]) for g in rows]
    log=[]
    results={}
    for t in range(102,1254):
        games={}
        for seed in SEEDS:
            games[f'knn{seed}'],games[f'fair{seed}']=predict(masks,rows,t,seed)
        log.append(games.copy())
        if t>=700:
            games.update(first71=a[t+1],first130=b[t+1])
        truth=set(rows[t][:6])
        for k,g in games.items():
            check(len(set(g))==6)
            results.setdefault(k,[]).append(len(truth&set(g)))
    # Recreate selected forecasts using prefix data only.
    for t in (102,700,1112,1253):
        check(predict(masks[:t],rows[:t],t,SEEDS[0])[0]==log[t-102]['knn15001'])
    bench={k:report(h[-554:]) for k,h in results.items()}
    for k,v in read(144)['models'].items():
        bench['144_'+k]=v['hits']
    check(read(136)['history']==read(145)['history']==old['history'])
    bench['136_fixed']=read(136)['historyTest']['hits']
    for k,v in read(145)['models'].items():
        if k not in ('prior','pairs','direct'):
            check(v['n']==554)
            bench['145_'+k]=v['hits']
    for k,v in read(146)['models'].items():
        bench['146_'+k]=v['test']['hits']
    for k,v in zip(('147','148','149'),old['late']):
        check(v['n']==554)
        bench[k]=v['hits'][2:]
    p4=11350/comb(45,6)
    p5=235/comb(45,6)
    summary={}
    for k,h in results.items():
        test=h[-554:]
        summary[k]=dict(early=report(h[:-554]) if len(h)>554 else None,
            full=report(h),lateMean=round(sum(test)/554,7),
            allEvents=[r for r,v in enumerate(h,1255-len(h)) if v>=4],
            events=[r for r,v in enumerate(test,701) if v>=4],
            tail4=tail([p4]*554,bench[k][1]))
    primary=results['knn15001'][-554:]
    return dict(history=digest(rows),ledger=digest(log),commonWindow=[701,1254],
        benchmark=bench,details=summary,expected=[554*p4,554*p5],
        primaryDelta=interval([x-.8 for x in primary]),
        familyFiveBound=min(1,len(bench)*min(tail([p5]*554,v[2]) for v in bench.values())),
        familyBound=min(1,len(bench)*min(tail([p4]*554,v[1]) for v in bench.values())))

if __name__=='__main__':
    result=run(load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254])
    if '--verify' in sys.argv:
        check(result==read(150))
    print(json.dumps(result,indent=2))
