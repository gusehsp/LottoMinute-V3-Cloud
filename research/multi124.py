"""V12.4. Select disjoint swaps before grading. Python 3.13."""
from pathlib import Path
import sys,runpy,contextlib,io,json
from itertools import combinations
from collections import Counter
from math import comb
from heapq import nlargest
root=Path(__file__).parent
args=sys.argv[:]
sys.argv=sys.argv[:2]
with contextlib.redirect_stdout(io.StringIO()):
    src=runpy.run_path(str(root/'limit121.py'))
sys.argv=args
audit,locks,inputs=map(src.get,['audit','locks','data'])
rows,bon=src['rows'],src['bonus']
def matrix():return [[0]*45 for _ in range(45)]
mainPair,allPair=matrix(),matrix()
def update(i):
    for mat,items in ((mainPair,rows[i]),(allPair,rows[i]+[bon[i]])):
        for x,y in combinations(items,2):
            mat[x][y]+=1;mat[y][x]+=1
for i in range(700):update(i)
moves=[(x,y) for g,h in combinations(range(5),2) for x in range(6*g,6*g+6) for y in range(6*h,6*h+6)]
assert len(moves)==360
def search(z,mat,width=4):
    beam=[(0,tuple(z),0)]
    best=beam[0]
    out=[]
    for depth in range(1,5):
        options={}
        for score,state,used in beam:
            # affinity of each candidate to each of the five groups
            aff=[]
            for i in range(0,30,6):
                a,b,c,d,e,f=[mat[v] for v in state[i:i+6]]
                aff.append([a[j]+b[j]+c[j]+d[j]+e[j]+f[j] for j in range(45)])
            for x,y in moves:
                bits=(1<<x)|(1<<y)
                if used&bits:continue
                u,v=state[x],state[y]
                g,h=aff[x//6],aff[y//6]
                gain=g[v]+h[u]-g[u]-h[v]-2*mat[u][v]
                value=score+gain
                if len(options)>=width and value<=floor:continue
                work=list(state);work[x],work[y]=v,u
                key=tuple(work)
                options[key]=(value,key,used|bits)
                if len(options)>width:
                    options=dict((x[1],x) for x in nlargest(width,options.values(),key=lambda x:x[0]))
                if len(options)==width:floor=min(x[0] for x in options.values())
        beam=nlargest(width,options.values(),key=lambda x:x[0])
        if beam[0][0]>best[0]:best=beam[0]
        out.append(best[1])
    def total(state):
        return sum(mat[x][y] for i in range(0,30,6) for x,y in combinations(state[i:i+6],2))
    assert total(out[-1])-total(z)==best[0]
    assert all(set(u)==set(z) and sum(x!=y for x,y in zip(u,z))<=2*d for d,u in enumerate(out,1))
    return out
names=['base','main1','main2','main3','main4','seven1','seven2','seven3','seven4','random']
log=[]
for n in range(174,len(audit)):
    t,(_,_,ids),main,bonus=inputs[n]
    assert t==n+527
    lead=sum(int(x[15][0]>=4)-int(x[1][0]>=4) for x in audit[n-52:n])
    z=locks[n][14 if lead>0 else 0]
    configs=[z]+search(z,mainPair)+search(z,allPair)+[ids[:30]]
    truth=set(main)
    def grade(seq):
        gs=[seq[i:i+6] for i in range(0,30,6)]
        h=[len(set(g)&truth) for g in gs]
        return [max(h),int(any(v==6 or v==5 and bonus in g for v,g in zip(h,gs))),int(any(v==4 and bonus in g for v,g in zip(h,gs)))]
    scores=list(map(grade,configs))
    assert scores[0][0]==audit[n][15 if lead>0 else 1][0]
    log.append([t,len(set(z)&truth),int(bonus in z),scores])
    update(t-1)
def report(rs):
    def stats(i):
        def paired(h):
            w=sum(x[3][i][0]>=h>x[3][0][0] for x in rs)
            l=sum(x[3][0][0]>=h>x[3][i][0] for x in rs)
            return [w,l,min(1,2*sum(comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))]
        return dict(hits=[sum(x[3][i][0]>=h for x in rs) for h in (3,4,5,6)],top2=sum(x[3][i][1] for x in rs),
            fourBonus=sum(x[3][i][2] for x in rs),paired=[paired(h) for h in (3,4,5)],rare=[x[0] for x in rs if x[3][i][0]>=5])
    return {k:stats(i) for i,k in enumerate(names)}
ref=json.loads((root/'summary123.json').read_text())
for key,a in [('full',log),('first',log[:277]),('last',log[277:])]:
    q=report(a)
    for k,j in [('base','four52'),('main1','together')]:
        assert q[k]['hits']==ref[key][j]['hits']
if len(sys.argv)>2:
    prior=json.loads(Path(sys.argv[2]).read_text())['audit']
    assert len(prior)==len(log)==554 and all(x[:3]==[y[0],y[2],y[3]] and x[3][0][:2]==y[4][0] and x[3][1][:2]==y[4][2] for x,y in zip(log,prior))
pool=[[sum(r[1]==m and r[2]==b for r in log) for b in (0,1)] for m in range(7)]
assert sum(sum(row) for row in pool[:5])+pool[5][0]==396
# Under fair draws, the seven drawn balls form a uniform subset.
q=sum(comb(30,h)*comb(15,7-h) for h in (6,7))/comb(45,7)
eligible=sum(pool[6])+pool[5][1]
assert eligible==158
reference=dict(expectedEligible=q*554,upper=sum(comb(554,j)*q**j*(1-q)**(554-j) for j in range(eligible,555)),
    zeroFive=(1-1175/comb(45,6))**554,zeroTop2=(1-35/comb(45,6))**554)
print(json.dumps(dict(reference=reference,full=report(log),first=report(log[:277]),last=report(log[277:]),pool=pool,audit=log),separators=(',',':')))
