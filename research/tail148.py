"""V14.8: optimize the four-hit tail of the frozen V14.7 mixture."""
from online147 import *
import subprocess
from itertools import combinations

def jobs(rows):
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
            order=sorted(N,key=lambda i:(-avg[i],i))
            yield dict(weights=ws,coef=[a/p[0] for a,p in zip(mix,params)],order=order),picks
            ratios=[TOTAL*prod(w[i] for i in g[:6])/z for w,(z,_) in zip(ws,params)]
            likelihood=sum(a*r for a,r in zip(mix,ratios))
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


def solve(items):
    child=subprocess.run(['node',str(ROOT/'search148.cjs')],input=json.dumps(items),
                         capture_output=True,text=True,check=True)
    return json.loads(child.stdout)

def coeff(w):
    a=[1.]+[0.]*6
    for x in w:
        for k in range(6,0,-1):
            a[k]+=a[k-1]*x
    return a

def prob(job,g):
    ans=0.
    for w,c in zip(job['weights'],job['coef']):
        yes=coeff([w[i] for i in g])
        no=coeff([v for i,v in enumerate(w) if i not in g])
        ans+=c*sum(yes[k]*no[6-k] for k in (4,5,6))
    return ans

def test_search():
    rng=random.Random(148)
    small=[]
    for _ in range(8):
        weights=[[rng.uniform(.5,2.) for i in range(11)] for j in LABELS]
        small.append(dict(weights=weights,coef=[1/len(weights)/normalize(w)[0] for w in weights],
                          order=rng.sample(range(11),11)))
    for case,res in zip(small,solve(small)):
        optimum=max(prob(case,g) for g in combinations(range(11),6))
        check(abs(res['best']-optimum)<1e-12 and abs(prob(case,res['choice'])-optimum)<1e-12)

def fair_tail(n,total):
    # Under the fair independent null any pre-draw single ticket has this law.
    mass=[comb(6,j)*comb(39,6-j)/TOTAL for j in range(7)]
    dist=[1.]
    for _ in range(n):
        nxt=[0.]*min(len(dist)+6,total)
        for k,x in enumerate(dist):
            for j,p in enumerate(mass):
                if k+j>=total:
                    break
                nxt[k+j]+=p*x
        dist=nxt
    return round(1-sum(dist),8)

def report148(rows,answers=None):
    old=json.loads((ROOT/'summary147.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==old['history'])
    inputs,picks=zip(*jobs(rows))
    check(digest(picks)==old['ledger'])
    if answers is None:
        answers=solve(inputs)
    check(len(answers)==len(inputs)==1152)
    results=[]
    events=[]
    for t,(inp,baseline,sol) in enumerate(zip(inputs,picks,answers),102):
        a=baseline[0][-1]
        b=sol['choice']
        check(len(set(b))==len(b)==6 and min(b)>=0 and max(b)<45)
        pa,pb=prob(inp,a),prob(inp,b)
        check(abs(pb-sol['best'])<1e-12 and pb>=pa-1e-14)
        truth=set(rows[t][:6])
        h,k=len(truth.intersection(a)),len(truth.intersection(b))
        if max(h,k)>=4:
            events.append([t+1,h,k,rows[t][6] in b])
        results.append((h,k,pa,pb,len(set(a)-set(b))))
    def part(data):
        def one(j):
            hs=[r[j] for r in data]
            return dict(mean=round(sum(hs)/len(hs),6),
                hits=[sum(x>=k for x in hs) for k in (3,4,5,6)],
                estimatedFour=round(sum(r[j+2] for r in data),8))
        return dict(n=len(data),baseline=one(0),optimized=one(1),
                    changed=sum(r[4]>0 for r in data),
                    improved=sum(r[1]>r[0] for r in data),
                    worse=sum(r[1]<r[0] for r in data))
    summary=part(results)
    check(summary['baseline']['hits']==old['full']['mix']['seeds'][0]['hits'])
    return dict(history=old['history'],ledger=digest([x['choice'] for x in answers]),
                full=summary,early=part(results[:598]),late=part(results[598:]),
                events=events,fairMeanTail=fair_tail(len(results),sum(r[1] for r in results)),fairExpected=round(1152*11350/TOTAL,8),
                delta4=interval([int(r[1]>=4)-int(r[0]>=4) for r in results]),
                deltaMean=interval([r[1]-r[0] for r in results]))

if __name__=='__main__':
    test_search()
    result=report148(load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254])
    if '--verify' in sys.argv:
        check(result==json.loads((ROOT/'summary148.json').read_text()))
    print(json.dumps(result,indent=2))
