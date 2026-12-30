import json,sys
from math import comb,fsum
from statistics import mean
r=json.load(open(sys.argv[1],encoding="utf-8-sig"))
rows=r.pop("audit")
assert [x[0] for x in rows]==list(range(701,1255))
if len(sys.argv)>2:
    prior=json.load(open(sys.argv[2],encoding='utf-8-sig'))['audit']
    assert len(prior)==554 and all(x[1]==y[1] and x[3]==y[6] for x,y in zip(rows,prior))
def summarize(rs):
    return [dict(atLeast=[sum(x[i][0]>=h for x in rs) for h in [3,4,5,6]],
        top2=sum(x[i][2] for x in rs),average=mean(x[i][1] for x in rs)/5)
        for i in [1,2,3]]
def paired(h):
    a=sum(x[2][0]>=h>x[1][0] for x in rows)
    b=sum(x[1][0]>=h>x[2][0] for x in rows)
    return [a,b,min(1,2*sum(comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b))]
print(json.dumps(dict(**r,full=summarize(rows),first=summarize(rows[:277]),last=summarize(rows[277:]),
    predicted5=[fsum(x[i] for x in rows) for i in (4,5)],paired=[paired(h) for h in (3,4,5)],
    fair5=554*1175/comb(45,6),rounds4=[x[0] for x in rows if x[2][0]>=4]),indent=2))
