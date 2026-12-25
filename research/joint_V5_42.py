"""Run in the directory containing history_1254.csv. Exploratory, no future draws."""
from pathlib import Path
from itertools import product,combinations
from math import comb
import numpy as np, hashlib, csv,json
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
def kernel():
    K=np.zeros((45,45));valid=0
    for path in product([(0,0),(1,0),(-1,0),(0,1),(0,-1)],repeat=4):
        for x in range(45):
            r,c=divmod(x,7)
            for i,j in path:
                r+=i;c+=j
                if not (0<=r<7 and 0<=c<7 and r*7+c<45):break
            else:
                K[x,r*7+c]+=1;valid+=1
    assert valid==18305
    K+=(625-K.sum(1,keepdims=True))/45
    np.testing.assert_allclose(K.sum(1),625)
    return K/625
K=kernel()
def signals(prev):
    return .85*K[prev[:,:6]].mean(1)+.15*K[prev[:,6]]
def conditional(q,x):
    z=q.copy();np.put_along_axis(z,x,0,axis=1)
    return .9*(z>0)/(q.shape[1]-x.shape[1])+.1*z/z.sum(1,keepdims=True)
def score(h):
    q=signals(h[:-1]);x=h[1:,:6];b=h[1:,6]
    # select an anchor with probability .10 and fill five remaining slots uniformly
    main=.9+.1*45/6*np.take_along_axis(q,x,1).sum(1)
    p=conditional(q,x)
    np.testing.assert_allclose(p.sum(1),1)
    u=p[np.arange(len(x)),b]
    return np.column_stack([np.log(main),np.log(39*u),np.log(main*39*u),2*u-(p*p).sum(1)-1/39])
def test():
    X=np.array(list(combinations(range(9),6)));q=np.tile(np.arange(1,10)/45,(len(X),1))
    p=conditional(q,X);m=.9+.1*9/6*np.take_along_axis(q,X,1).sum(1)
    np.testing.assert_allclose((m[:,None]*p).sum()/len(X),1)
    assert not np.take_along_axis(p,X,1).any()
    np.testing.assert_allclose(p.sum(1),1)
def sample(q,g):
    x=np.argsort(g.random((len(q),45)),axis=1)
    a=(q.cumsum(1)<g.random((len(q),1))).sum(1)
    j=np.argmax(x==a[:,None],axis=1);i=np.where(g.random(len(q))<.1)[0]
    x[i,0],x[i,j[i]]=x[i,j[i]],x[i,0].copy()
    return x[:,:6]
def tickets(h):
    q=signals(h[:-1]);out={};scores=[];details={}
    for arm in range(2):
        rows=[];events=[];counts=np.zeros(6,int)
        for seed in range(542800+10*arm,542804+10*arm):
            g=np.random.default_rng(seed);Q=np.repeat(q,5,axis=0)
            x=sample(Q,g) if not arm else g.random(Q.shape).argsort(1)[:,:6]
            x=np.sort(x.reshape(-1,5,6),axis=2)
            for t in range(len(q)):
                assert len(set(map(tuple,x[t])))==5
            n=(x[:,:,:,None]==h[1:,None,None,:6]).any(3).sum(2)
            b=(x==h[1:,None,6,None]).any(2)
            counts+=[n.sum(),(n>=4).sum(),(n>=5).sum(),((n==4)&b).sum(),((n==5)&b).sum(),(n==6).sum()]
            for t,j in zip(*np.where(n>=5)):
                events.append((int(t+701),tuple(map(int,x[t,j]+1)),int(n[t,j]),bool(b[t,j])))
            rows.append(n.mean(1))
        scores.append(np.mean(rows,axis=0))
        out[['model','uniform'][arm]]=dict(n=20*len(q),mean=float(scores[-1].mean()),counts_sum_ge4_ge5_fourbonus_second_first=counts.tolist(),unique5plus=sorted(set(events)),unique_top2=sum(int(n==6 or b) for _,_,n,b in set(events)))
    return out,np.stack(scores,1)
def bootstrap(z):
    g=np.random.default_rng(542777);n=len(z)
    i=(g.integers(n,size=(5000,(n+19)//20,1))+np.arange(20))%n
    return np.quantile(z[i.reshape(5000,-1)[:,:n]].mean(1),[.025,.975],axis=0).T.tolist()
def run():
    test()
    f='history_1254.csv';assert sha(f)=='d147ca0a56c6d01b12537c554696929038c1fb6134f00a05a3fa4ca93fa53948'
    a=np.array(sorted([[int(r[0].replace(',',''))]+list(map(int,r[1:8])) for r in list(csv.reader(open(f,encoding='utf-8-sig')))[1:] if r]))
    assert np.array_equal(a[:,0],np.arange(1,1255))
    h=a[699:,1:]-1;z=score(h);t,s=tickets(h)
    for i in (1,139,278,500):
        alt=h.copy();alt[i:]=(alt[i:]+7)%45
        np.testing.assert_array_equal(signals(alt[:i]),signals(h[:i]))
        np.testing.assert_array_equal(score(alt)[:i-1],z[:i-1])
        alt=h.copy();alt[i:,6]=(alt[i:,6]+1)%45
        np.testing.assert_array_equal(conditional(signals(alt[:i]),alt[1:i+1,:6]),conditional(signals(h[:i]),h[1:i+1,:6]))
    sim=[]
    for seed in range(542100,542612):
        g=np.random.default_rng(seed);y=g.random((555,45)).argsort(1)[:,:7]
        sim.append(score(y).mean(0))
    sim=np.array(sim);p=(1+(sim[:,:3]>=z[:,:3].mean(0)).sum(0))/513
    # Positive control: replace only bonus conditionally, preserving fair main sets.
    positive=[]
    for seed in range(543100,543132):
        g=np.random.default_rng(seed);y=g.random((555,45)).argsort(1)[:,:7]
        for i in range(1,len(y)):
            v=K[y[i-1,:6]].mean(0)*.85+.15*K[y[i-1,6]]
            v[y[i,:6]]=0;y[i,6]=g.choice(45,p=v/v.sum())
        positive.append(score(y).mean(0))
    x=np.c_[z,s[:,0]-s[:,1]]
    np.savez_compressed('paths42.npz',historical=z,round_means=s,fair=sim,positive=positive)
    r=dict(version='V5.42',input_sha256=sha(f),code_sha256=sha(__file__),scope='701-1254 reused historical only; previous main .85, previous bonus .15. Equal 625 paths, invalid uniform. Main anchor and conditional bonus each 10%. No tuning. Bonus conditional on current main, not a pre-draw number pick.',columns=['main log gain','bonus conditional log gain','joint log gain','conditional bonus Brier sum gain','ticket mean difference'],mean=x.mean(0).tolist(),block20_95_descriptive=bootstrap(x),fair512_avg=sim.mean(0).tolist(),upper_p_plus_one=p.tolist(),bonferroni3=np.minimum(1,3*p).tolist(),provisional4261plus3=np.minimum(1,4264*p).tolist(),positive32_avg=np.mean(positive,0).tolist(),tickets=t,checks='18305 valid paths, 9 choose 6 joint normalization, four future mutations, five distinct tickets per seed-round',limitations='Prior multiplicity unknown. 4261 provisional baseline only. Artificial positive controls, no prospective scoring. Four seeds per arm averaged within round. No favorable evidence assumed.')
    Path('result_V5_42.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__':run()
