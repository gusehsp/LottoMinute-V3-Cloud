"""Check reserved layout on an earlier disjoint scoring window."""
from tickets139 import *
from transfer131 import interval

def compare(rows,start,stop):
    results = {}
    for name,fn in [('baseline',pack),('reserved',preserve)]:
        rs=[]
        for t in range(start,stop,26):
            z=scores(rows[:t],52)
            order=sorted(PAIRS,key=z.get,reverse=True)
            gs=fn(order,z)
            check(len(set(sum(gs,[])))==30)
            rs.extend(grade(gs,set(g[:6]),g[6]) for g in rows[t:min(t+26,stop)])
        check(len(rs)==stop-start)
        results[name]=rs
    a,b=results.values()
    return dict(window=[start+1,stop],
                models={k:dict(covered=sum(r[1] for r in v),
                    hits=[sum(r[0]>=j for r in v) for j in (3,4,5,6)],
                    top2=sum(r[2] for r in v)) for k,v in results.items()},
                delta4=interval([int(y[0]>=4)-int(x[0]>=4) for x,y in zip(a,b)]),
                deltaCoverage=interval([y[1]-x[1] for x,y in zip(a,b)]),
                reservedVsFour=interval([y[1]-4 for y in b]))

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    frozen=json.loads((ROOT/'summary139.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==frozen['history'])
    results=[compare(rows,102,700),compare(rows,700,1254)]
    for k,v in results[1]['models'].items():
        check(all(frozen['models']['52' if k=='baseline' else k][key]==x for key,x in v.items()))
    print(json.dumps(results,indent=2))
