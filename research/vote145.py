"""Exploratory agreement-weighted single ticket; no future registration."""
from choose145 import *

def consensus(rows):
    ref=json.loads((ROOT/'summary142.json').read_text(encoding='utf-8-sig'))
    old=json.loads((ROOT/'summary145.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==old['history']==ref['history'])
    train,nums,hits,events=[],[],[],[]
    votes=[[0,0] for _ in range(5)]
    log=[]
    for start,label,_ in ref['choices']:
        t=start-(start-102)%int(label)
        gs=layouts(rows[t-52:t])[0]['five']
        for r in range(start,min(start+13,len(rows))):
            hist=rows[r-52:r]
            x,z=features(gs,hist),vectors(hist)
            if r==700:
                wp=fit(train,lambda y:comb(y,2))
                wd=fit(train,lambda y:int(y>=4))
                wn=fit(nums,int)
            if r>=700:
                s=score(z,wn)
                four=[gs[rank(gs,hist)[0]],gs[order(score(x,wp))[0]],
                      gs[order(score(x,wd))[0]],order(s)[:6]]
                v=[sum(i in game for game in four) for i in range(45)]
                chosen=sorted(range(45),key=lambda i:(-v[i],-s[i],i))[:6]
                log.append([r+1,chosen])
            truth=set(rows[r][:6])
            if r<700:
                train.append((x,[len(set(g)&truth) for g in gs]))
                nums.append((z,[int(i in truth) for i in range(45)]))
            else:
                for i,n in enumerate(v):
                    votes[n][0]+=1
                    votes[n][1]+=i in truth
                h=len(truth.intersection(chosen))
                hits.append(h)
                if h>=4:
                    events.append([r+1,h,rows[r][6] in chosen])
    check(votes==old['votes'])
    return dict(ledger=digest(log),results=stats(hits),early=stats(hits[:277]),
                late=stats(hits[277:]),events=events,
                meanVsFair=interval([x-.8 for x in hits]))

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    print(json.dumps(consensus(rows)))
