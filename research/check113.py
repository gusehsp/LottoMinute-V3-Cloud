import json,sys
from math import comb,fsum
r=json.load(open(sys.argv[1],encoding='utf-8-sig'))
a=r['audit']
assert len(a)==554
q=5*sum(comb(6,h)*comb(39,6-h) for h in (4,5,6))/comb(45,6)
def paired(i):
    x=sum(v[i][0]>=4>v[5][0] for v in a)
    y=sum(v[5][0]>=4>v[i][0] for v in a)
    p=min(1,2*sum(comb(x+y,j) for j in range(min(x,y)+1))/2**(x+y))
    return dict(won=x,lost=y,p=p)
fair=fsum(comb(554,j)*q**j*(1-q)**(554-j) for j in range(8,555))
print(json.dumps(dict(expected=554*q,fair8=fair,adjusted7=min(1,7*fair),
    vs52={k:paired(i) for i,k in enumerate(r['full'],3)},
    rounds26=[x[0] for x in a if x[4][0]>=4])))