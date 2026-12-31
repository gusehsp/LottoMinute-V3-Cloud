"""V14.5: one ticket only. Exploratory fixed historical split."""
from rank144 import (ROOT,rank,load,digest,check,layouts,interval,Path,sys,json,
                     features,fit,stats,comb,lru_cache,tail)
from direct144 import vectors

def score(x,w):
    return [sum(a*b for a,b in zip(v,w)) for v in x]

def order(s):
    return sorted(range(len(s)),key=lambda i:-s[i])

def run(rows):
    old=json.loads((ROOT/'summary144.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==old['history'])
    @lru_cache(None)
    def get(t):
        return layouts(rows[t-52:t])[0]['five']
    tr,nums,log,numberlog,newlog=[],[],[],[],[]
    past={'13':[],'26':[]}
    keys=['prior','pairs','direct','number','second','choose','replace']
    hits={k:[] for k in keys}
    # [available number-rounds, winning number-rounds]
    votes=[[0,0] for _ in range(5)]
    switched=added=lost=0
    cases=[]
    for t in range(102,1254):
        if (t-102)%13==0:
            models={'13':get(t),'26':get(t-(t-102)%26)}
            label='13' if sum(past['13'][-52:])>sum(past['26'][-52:]) else '26'
            gs=models[label]
        hist=rows[t-52:t]
        x=features(gs,hist)
        z=vectors(hist)
        if t==700:
            check(len(tr)==len(nums)==598)
            wp=fit(tr,lambda n:comb(n,2))
            wd=fit(tr,lambda n:int(n>=4))
            wn=fit(nums,int)
        if t>=700:
            s=score(z,wn)
            a,b=order(score(x,wp))[:2]
            j=max((a,b),key=lambda k:sum(s[i] for i in gs[k]))
            switched+=int(j==b)
            games=dict(prior=gs[rank(gs,hist)[0]],pairs=gs[a],
                       direct=gs[order(score(x,wd))[0]],number=order(s)[:6],
                       second=gs[b],choose=gs[j])
            log.append([t+1,[games[k] for k in keys[:3]]])
            numberlog.append(games['number'])
            v=[sum(i in games[k] for k in keys[:4]) for i in range(45)]
            # Separate replacement arm starts from the pair model's first ticket.
            incoming=max((i for i in range(45) if not v[i]),key=s.__getitem__)
            outgoing=min(gs[a],key=s.__getitem__)
            games['replace']=sorted((set(gs[a])-{outgoing})|{incoming})
            check(all(len(game)==len(set(game))==6 for game in games.values()))
            newlog.append([t+1,games])
        truth=set(rows[t][:6])
        for k,m in models.items():
            past[k].append(max(len(set(g)&truth) for g in m))
        y=[len(set(g)&truth) for g in gs]
        if t<700:
            tr.append((x,y))
            nums.append((z,[int(i in truth) for i in range(45)]))
            continue
        for i,n in enumerate(v):
            votes[n][0]+=1
            votes[n][1]+=i in truth
        added+=incoming in truth
        lost+=outgoing in truth
        for k in keys:
            hits[k].append(len(set(games[k])&truth))
        if max(h[-1] for h in hits.values())>=4:
            cases.append([t+1,{k:h[-1] for k,h in hits.items()},a==j])
    check(digest(log)==old['ledger'])
    check(digest(numberlog)=='5a35495b609b2eb6e5763df6b123072a8c0dbd376907ca5a79791368aed347be')
    check(sum(hits['replace'])-sum(hits['pairs'])==added-lost)
    check(sum(n for n,m in votes)==554*45 and sum(m for n,m in votes)==554*6)
    p4=old['fairExpected4']/554
    result={}
    for k,h in hits.items():
        check(len(h)==554)
        result[k]=dict(**stats(h),halves=[stats(h[:277]),stats(h[277:])],
                       tail4=tail([p4]*554,sum(i>=4 for i in h)))
    def compare(k):
        return dict(mean=interval([u-v for u,v in zip(hits[k],hits['pairs'])]),
                    four=interval([int(u>=4)-int(v>=4) for u,v in zip(hits[k],hits['pairs'])]))
    return dict(history=old['history'],ledger=digest(newlog),training=[103,700],
                test=[701,1254],models=result,votes=votes,switched=switched,
                added=added,lost=lost,events=cases,
                vsFirst={k:compare(k) for k in ('second','choose','replace')})

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    result=run(rows)
    if '--verify' in sys.argv:
        check(result==json.loads((ROOT/'summary145.json').read_text()))
    print(json.dumps(result,indent=2))
