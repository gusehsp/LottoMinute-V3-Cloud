"""V14.9 five-hit optimization with a fixed V14.7 forecasting model."""
from tail148 import (jobs,solve,normalize,ROOT,load,check,digest,interval,TOTAL)
from itertools import combinations
from pathlib import Path
from math import comb,prod
import json,sys,random,subprocess

def search(items):
    result=subprocess.run(['node',str(ROOT/'search149.cjs')],input=json.dumps(items),
                          text=True,capture_output=True,check=True)
    return json.loads(result.stdout)

def p5(item,g):
    return sum(c*prod(w[i] for i in g)*(1+sum(1/w[i] for i in g)*sum(w[j] for j in range(len(w)) if j not in g))
               for c,w in zip(item['coef'],item['weights']))

def verify():
    rng=random.Random(149)
    tests=[]
    for _ in range(10):
        ws=[[rng.uniform(.5,2) for i in range(11)] for j in range(6)]
        tests.append(dict(weights=ws,coef=[1/6/normalize(w)[0] for w in ws],order=rng.sample(range(11),11)))
    for item,out in zip(tests,search(tests)):
        allg=list(combinations(range(11),6))
        mass={g:sum(c*prod(w[x] for x in g) for c,w in zip(item['coef'],item['weights'])) for g in allg}
        check(abs(sum(mass.values())-1)<1e-10)
        opt=max(sum(m for g,m in mass.items() if len(s.intersection(g))>=5) for s in map(set,allg))
        check(abs(out['best']-opt)<1e-12 and abs(p5(item,out['choice'])-opt)<1e-12)

def audit(rows,prior=None,current=None):
    old=json.loads((ROOT/'summary148.json').read_text(encoding='utf-8-sig'))
    ref=json.loads((ROOT/'summary147.json').read_text(encoding='utf-8-sig'))
    inputs,picks=zip(*jobs(rows))
    check(digest(rows)==old['history'] and digest(picks)==ref['ledger'])
    if prior is None:
        prior=solve(inputs)
    if current is None:
        current=search(inputs)
    check(len(prior)==len(current)==1152 and digest([x['choice'] for x in prior])==old['ledger'])
    hits=[[],[],[]]
    expected=[0.,0.,0.]
    events=[]
    changes=0
    missRanks=[]
    for r,(job,a,b,c) in enumerate(zip(inputs,picks,prior,current),103):
        games=[a[0][-1],b['choice'],c['choice']]
        check(all(len(set(g))==len(g)==6 and 0<=min(g)<=max(g)<45 for g in games))
        ps=[p5(job,g) for g in games]
        check(abs(ps[2]-c['best'])<1e-13 and ps[2]>=max(ps)-1e-15)
        changes+=games[1]!=games[2]
        truth=set(rows[r-1][:6])
        for i,g in enumerate(games):
            expected[i]+=ps[i]
            hits[i].append(len(truth.intersection(g)))
        if hits[1][-1]==3:
            rest=[v for v in job['order'] if v not in games[1]]
            missRanks.append(min(rest.index(v)+1 for v in truth-set(games[1])))
        if max(h[-1] for h in hits)>=4:
            events.append([r,[h[-1] for h in hits],rows[r-1][6] in games[2]])
    def summary(h):
        return dict(n=len(h),total=sum(h),mean=round(sum(h)/len(h),7),
                    hits=[sum(v>=i for v in h) for i in range(1,7)])
    def diff(a,b):
        table=[[0]*7 for _ in range(7)]
        for x,y in zip(a,b):
            table[x][y]+=1
        return dict(table=table,meanDelta=interval([y-x for x,y in zip(a,b)]))
    check(summary(hits[1])['hits'][2:]==old['full']['optimized']['hits'])
    return dict(history=old['history'],ledger=digest([x['choice'] for x in current]),
                estimates=[round(x,10) for x in expected],fairExpected=1152*235/TOTAL,
                fairZero=(1-235/TOTAL)**1152,changed=changes,events=events,
                missing=dict(n=len(missRanks),first=sum(i==1 for i in missRanks),
                             topFive=sum(i<=5 for i in missRanks),
                             fairTopFive=len(missRanks)*(1-comb(34,3)/comb(39,3))),
                full=[summary(h) for h in hits],early=[summary(h[:598]) for h in hits],
                late=[summary(h[598:]) for h in hits],d48=diff(*hits[:2]),d49=diff(*hits[1:]))

if __name__=='__main__':
    verify()
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    out=audit(rows)
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary149.json').read_text()))
    print(json.dumps(out,indent=2))
