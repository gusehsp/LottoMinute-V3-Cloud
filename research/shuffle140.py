"""Shuffle once per 26 draws, matching the V14.0 refresh schedule."""
from tickets139 import *

def mask(g):
    return sum(1<<i for i in g)

def estimate(rows,reps=10000):
    rng=random.Random(140026)
    counts=[0]*reps
    for t in range(102,1254,26):
        z=scores(rows[:t],52)
        pool=sorted(sum(preserve(sorted(PAIRS,key=z.get,reverse=True),z),[]))
        targets=[mask(g[:6]) for g in rows[t:t+26] if len(set(g[:6])&set(pool))>=5]
        if not targets:
            continue
        for r in range(reps):
            rng.shuffle(pool)
            tickets=[mask(pool[i:i+6]) for i in range(0,30,6)]
            counts[r]+=sum(any((g&ticket).bit_count()>=5 for ticket in tickets) for g in targets)
    return dict(trials=reps,atLeastOne=sum(n>0 for n in counts),total=sum(counts))

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    check(digest(rows)==json.loads((ROOT/'summary140.json').read_text(encoding='utf-8-sig'))['history'])
    print(estimate(rows))
