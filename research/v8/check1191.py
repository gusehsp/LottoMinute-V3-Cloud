"""Independent prefix check for the historical 1191 case."""
import csv,sys,random,math,itertools
from statistics import mean
with open(sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv') as f:
    prefix=[list(map(int,row[2:9])) for row in itertools.islice(csv.reader(f),1,1191)]
assert len(prefix)==1190
A=[[2000.*int(i==j) for i in range(8)] for j in range(8)]
b=[0.]*8
rng=random.Random(89001)
for t in range(104,1191):
    raw=[]
    for j in range(1,46):
        recent=[int(j in x[:6]) for x in reversed(prefix[t-104:t])]
        raw.append([sum(recent[:w]) for w in [4,13,52,104]]+[
            (recent[:52]+[1]).index(1),sum(x[6]==j for x in prefix[t-52:t]),int(j==prefix[t-1][6]),
            sum(abs(v-j)==1 for v in prefix[t-1][:6])])
    cols=[]
    for col in zip(*raw):
        m=mean(col);s=math.sqrt(mean((x-m)**2 for x in col)) or 1
        cols.append([(v-m)/s for v in col])
    if t>=500:
        ids=list(range(1,46));rng.shuffle(ids)
    if t==1190:break
    for i,ci in enumerate(cols):
        b[i]+=sum(ci[j-1] for j in prefix[t])
        for k,ck in enumerate(cols):A[i][k]+=sum(x*y for x,y in zip(ci,ck))
L=[[0.]*8 for _ in range(8)]
for i in range(8):
    for j in range(i+1):
        val=A[i][j]-sum(L[i][k]*L[j][k] for k in range(j))
        L[i][j]=math.sqrt(val) if i==j else val/L[j][j]
for i in range(8):b[i]=(b[i]-sum(L[i][k]*b[k] for k in range(i)))/L[i][i]
for i in reversed(range(8)):b[i]=(b[i]-sum(L[k][i]*b[k] for k in range(i+1,8)))/L[i][i]
order=sorted(ids,key=lambda j:round(sum(c[j-1]*v for c,v in zip(cols,b)),13),reverse=True)
games=[[order[i] for i in g] for g in [[0,1,2,3,10,12],[0,4,5,6,10,13],[1,4,7,8,11,14],[2,5,7,9,11,15],[3,6,8,9,16,17]]]
print(order[:18],games)
with open(sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv') as f:
    result=list(map(int,next(itertools.islice(csv.reader(f),1191,None))[2:9]))
assert order[1]==result[-1] and max(len(set(g)&set(result[:6])) for g in games)==5
print(result)
