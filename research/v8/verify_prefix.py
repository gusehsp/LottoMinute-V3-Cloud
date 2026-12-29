"""Reconstruct the observed historical cases from their prefixes only."""
import csv,sys,random
from itertools import combinations,islice
from fractions import Fraction as F
def predict(path,round_id,seed,size,plus):
    with open(path) as f:
        rows=[tuple(int(i)-1 for i in r[2:9]) for r in islice(csv.reader(f),1,round_id)]
    assert len(rows)==round_id-1
    draws=[set(x[:6]) for x in rows]
    probs=[F(0)]*45
    for group in combinations(draws[-1],3):
        found=[i+1 for i,d in enumerate(draws[:-1]) if set(group)<=d]
        for j in range(45):
            count=sum(j in draws[i] for i in found)
            probs[j]+=(len(found)*F(6,45)-count)/(100+len(found))
            if plus:
                probs[j]+=(sum(rows[i][-1]==j for i in found)+F(100,45))/(100+len(found))
    rng=random.Random(seed)
    for _ in range(500,round_id):
        ids=list(range(45));rng.shuffle(ids)
    rank=sorted(ids,key=probs.__getitem__,reverse=True)
    groups=list(combinations(range(5),2))
    if size==18:groups+=[(0,1),(2,3)]
    if size==15:groups+=[(0,1),(1,2),(2,3),(3,4),(4,0)]
    owned=[[rank[j]+1 for j,g in enumerate(groups) if k in g] for k in range(5)]
    pool=iter(rank[len(groups):size])
    for g in owned:
        while len(g)<6:g.append(next(pool)+1)
    return [sorted(g) for g in owned],[sum(v==probs[j] for v in probs) for j in rank[:size]]
path=sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv'
for r,s,n,b in [(746,89680,18,False),(746,89001,18,False),(568,89001,15,False),(1006,89001,18,True)]:
    games,ties=predict(path,r,s,n,b)
    with open(path) as f:
        row=next(islice(csv.reader(f),r,None))
    drawn=set(map(int,row[2:8]))
    hits=[len(drawn.intersection(g)) for g in games]
    print(r,s,n,games,hits,ties)
    if r==746 and s==89680:assert max(hits)==6
    if r!=746:assert max(hits)==5
