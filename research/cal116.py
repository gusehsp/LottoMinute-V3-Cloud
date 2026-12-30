"""V11.6. Prequential calibration of the frozen V11.5 inputs, Python 3.13."""
import json,sys,random
from math import fsum,comb
from statistics import mean
data=json.load(open(sys.argv[1],encoding='utf-8-sig'))
assert [x[0] for x in data]==list(range(701,1255))
P=6/45
def marginal(models):
    result=[0.]*45
    for w,c in models:
        # c = mixture weight divided by sixth elementary symmetric sum.
        e=[1.]+[0.]*6
        for v in w:
            for h in range(6,0,-1):e[h]+=v*e[h-1]
        for i,v in enumerate(w):
            a=1.
            for h in range(1,6):a=e[h]-v*a
            result[i]+=c*v*a
    assert abs(sum(result)-6)<1e-10
    return result
def forecast(locked,n,residual,xy,xx,prior=1000):
    order,models,ids=locked
    raw=marginal(models)
    assert all(raw[i]+1e-12>=raw[j] for i,j in zip(order,order[1:]))
    # A common slope preserves ranking. Number effects have a 1000-round prior.
    slope=max(.05,min(1.,(.1+xy)/(.1+xx)))
    shrink=[P+slope*(v-P) for v in raw]
    bias=[s/(prior+n) for s in residual]
    center=mean(bias)
    local=[v+b-center for v,b in zip(raw,bias)]
    for values in (raw,shrink,local):
        assert min(values)>0 and max(values)<1 and abs(sum(values)-6)<1e-9
    alt=sorted(ids,key=local.__getitem__,reverse=True)
    return raw,shrink,local,alt,slope
def run(records,prior=1000):
    residual=[0.]*45
    xy=xx=0.
    bins=[[0.,0,0] for _ in range(5)]
    audit=[];trace=[]
    for n,(t,locked,truth,bonus) in enumerate(records):
        raw,shrink,local,alt,slope=forecast(locked,n,residual,xy,xx,prior)
        order=locked[0]
        trace.append((alt,slope,local))
        def grade(ranking):
            tickets=[ranking[i:i+6] for i in range(0,30,6)]
            hits=[len(set(g)&set(truth)) for g in tickets]
            return [max(hits),sum(hits),int(any(h==6 or h==5 and bonus in g for h,g in zip(hits,tickets)))]
        y=[float(i in truth) for i in range(45)]
        loss=[fsum((v-a)**2 for v,a in zip(pred,y))/45 for pred in (raw,shrink,local,[P]*45)]
        audit.append([t,grade(order),grade(alt),grade(locked[2]),loss,slope,len(set(order[:30])-set(alt[:30]))])
        for pos,i in enumerate(order):
            b=bins[pos//9]
            b[0]+=raw[i];b[1]+=int(y[i]);b[2]+=1
            residual[i]+=y[i]-raw[i]
            xy+=(raw[i]-P)*(y[i]-P);xx+=(raw[i]-P)**2
    return audit,trace,[[s/n,h/n,h,n] for s,h,n in bins]
rows,trace,bins=run(data)
for i in [0,277,553]:
    mutated=data[:i]+[[data[i][0],data[i][1],[0,1,2,3,4,5],6]]
    assert trace[i]==run(mutated)[1][i]
if len(sys.argv)>2:
    prev=json.load(open(sys.argv[2],encoding='utf-8-sig'))['audit']
    assert len(prev)==554 and all(x[1]==y[1] and x[3]==y[3] for x,y in zip(rows,prev))
def report(a):
    def stats(i):
        return dict(hits=[sum(r[i][0]>=k for r in a) for k in (3,4,5,6)],
                    top2=sum(r[i][2] for r in a),avg=mean(r[i][1] for r in a)/5)
    return dict(raw=stats(1),local=stats(2),random=stats(3),brier=[mean(v) for v in zip(*(r[4] for r in a))])
def interval(i,j):
    # Paired circular block bootstrap. Loss reduction, positive favors i.
    d=[r[4][j]-r[4][i] for r in rows]
    n=len(d);k=26
    rng=random.Random(11601)
    def blocks(size):return [sum((d+d)[s:s+size]) for s in range(n)]
    whole=blocks(k);part=blocks(n%k)
    a=sorted((sum(rng.choices(whole,k=n//k))+rng.choice(part))/n for _ in range(10000))
    return [mean(d),a[249],a[9749]]
def compare(h):
    a=sum(x[2][0]>=h>x[1][0] for x in rows)
    b=sum(x[1][0]>=h>x[2][0] for x in rows)
    return [a,b,min(1,2*sum(comb(a+b,k) for k in range(min(a,b)+1))/2**(a+b))]
sensitivity={}
for k in (500,1000,2000):
    results,tickets,_=run(data,k)
    r=742-701
    _,locked,main,bonus=data[r]
    assert data[r][0]==742
    groups=[sorted(j+1 for j in tickets[r][0][i:i+6]) for i in range(0,30,6)]
    actual=sorted(i+1 for i in main)
    best=max(groups,key=lambda g:len(set(g)&set(actual)))
    sensitivity[k]=dict(stats=report(results)['local'],rare=[x[0] for x in results if x[2][0]>=5],
        best742=best,main742=actual,bonus742=bonus+1,hits742=len(set(best)&set(actual)))
print(json.dumps(dict(sensitivity=sensitivity,full=report(rows),first=report(rows[:277]),last=report(rows[277:]),
    bins=bins,changed=sum(r[6]>0 for r in rows),pairs=[compare(h) for h in (3,4,5)],
    slope=mean(r[5] for r in rows),rare=[r[0] for r in rows if r[2][0]>=5],
    intervals=dict(rawVsUniform=interval(0,3),shrinkVsRaw=interval(1,0),localVsRaw=interval(2,0),
                   localVsUniform=interval(2,3)),audit=rows),separators=(',',':')))
