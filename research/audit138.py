from drift137 import *
from collections import Counter
rows=[g[:6] for g in load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]]
out=json.loads((ROOT/'summary138.json').read_text())
def scan(t,w):
    a=Counter(i for g in rows[t-2*w:t-w] for i in g)
    b=Counter(i for g in rows[t-w:t] for i in g)
    return sum((a[i]-b[i])**2 for i in IDS)/w
W=(52,156,312)
ends=list(range(700,1254,26))+[1254]
best=max((scan(t,w),t,w) for t in ends for w in W)
check(best==(out['best']['score'],out['best']['t'],out['best']['window']))
for label in ('52','156','312','adaptive'):
    losses,hits=[],[]
    for t in ends[:-1]:
        w=max(W,key=lambda w:scan(t,w)) if label=='adaptive' else int(label)
        c=Counter(pair for g in rows[t-w:t] for pair in combinations(g,2))
        top=set(sorted(PAIRS,key=lambda p:-c[p])[:10])
        q=[.95*Q+.05*c[p]/w for p in PAIRS]
        for g in rows[t:t+26]:
            truth=set(combinations(g,2))
            hits.append(len(top & truth))
            losses.append(1e6*(sum((v-int(p in truth))**2 for p,v in zip(PAIRS,q))/990-Q*(1-Q)))
    r=out['forecasts'][label]
    check(sum(hits)==r['ten'] and abs(mean(losses)-r['deltaMicro'][0])<1e-7)
    print(label,sum(hits),[round(mean(x),5) for x in (losses[:277],losses[277:])])
