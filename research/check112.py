import json,sys
out=json.load(open(sys.argv[1],encoding='utf-8-sig'))['audit']
assert [r[0] for r in out]==list(range(701,1255))
from math import comb
p=[comb(30,i)*comb(15,6-i)/comb(45,6) for i in range(7)]
d=[1.]
for _ in range(554):
    q=[0.]*(len(d)+6)
    for j,x in enumerate(d):
        for i,v in enumerate(p):q[i+j]+=v*x
    d=q
a=out
u=sum(r[1][0]>=3>r[2][0] for r in a)
v=sum(r[2][0]>=3>r[1][0] for r in a)
print(json.dumps(dict(total=sum(r[1][1] for r in a),fairTail=sum(d[sum(r[1][1] for r in a):]),wins=u,losses=v,paired=min(1,2*sum(comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v)))))
