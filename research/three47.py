from overlap45 import common
from predict43 import history
from joint_V5_42 import *
from functools import lru_cache
from collections import Counter
N=comb(45,6)
@lru_cache(None)
def private(rest,left,groups):
    # groups = (private count, additional hits needed) sorted for cache reuse
    a={(0,0):1}
    for size,need in groups:
        b=Counter()
        for (drawn,wins),v in a.items():
            for j in range(min(size,left-drawn)+1):
                b[drawn+j,wins+(j>=need)]+=v*comb(size,j)
        a=b
    hist=[0]*6
    for (drawn,wins),v in a.items():hist[wins]+=v*comb(rest,left-drawn)
    return hist
def dist(T,n=45):
    sets=[set(map(int,t)) for t in T]
    c=Counter(x for t in sets for x in t)
    assert len(sets)==5 and all(len(t)==6 for t in sets) and min(c)>=0 and max(c)<n
    shared={x for x in c if c[x]>1}
    priv=[len(t-shared) for t in sets]
    H=[0]*6
    for k in range(min(6,len(shared))+1):
        for S in combinations(shared,k):
            key=tuple(sorted((p,max(0,3-len(t.intersection(S)))) for p,t in zip(priv,sets)))
            for j,v in enumerate(private(n-len(c),6-k,key)):H[j]+=v
    assert sum(H)==comb(n,6)
    assert sum(j*v for j,v in enumerate(H))==5*sum(comb(6,j)*comb(n-6,6-j) for j in range(3,7))
    return H
def split(T):
    # No current draw input. Preserve first occurrence, replace repeats with unused numbers.
    used=set();spare=iter(sorted(set(range(45))-set(T.ravel())))
    X=T.copy()
    for ix,x in np.ndenumerate(T):
        if x in used:X[ix]=next(spare)
        used.add(x)
    assert len(set(X.ravel()))==30
    return X
def run():
    for f,d in json.loads(Path('result_V5_46.json').read_text())['sha256'].items():assert sha(f)==d
    g=np.random.default_rng(547)
    for n in [8,10,12]:
        X=np.array(list(combinations(range(n),6)))
        for _ in range(40):
            T=g.random((5,n)).argsort(1)[:,:6]
            hits=(X[:,None,:,None]==T[None,:,None,:]).any(3).sum(2)
            np.testing.assert_array_equal(dist(T,n),np.bincount((hits>=3).sum(1),minlength=6))
    cases=[dist(common(i)) for i in range(7)]
    one=sum(comb(6,j)*comb(39,6-j) for j in range(3,7))
    assert cases[0][2:]==[4000,0,0,0] and N-cases[0][0]==5*one-4000
    prev=list(csv.reader(open('replay46.csv')))[1:]
    h=history();q=signals(h[:-1]);rows=[];arms={};stats=[]
    for arm,label in enumerate(['model','uniform']):
        A=[];obs=[]
        for seed in range(542800+10*arm,542804+10*arm):
            g=np.random.default_rng(seed);Q=np.repeat(q,5,axis=0)
            x=sample(Q,g) if not arm else g.random(Q.shape).argsort(1)[:,:6]
            for i,T in enumerate(x.reshape(-1,5,6)):
                mx=max(len(set(t)&set(u)) for t,u in combinations(T,2))
                hit=np.isin(T,h[i+1,:6]).sum(1)
                old=prev[len(rows)]
                assert old[:4]==[label,str(seed),str(i+701),str(mx)] and list(map(int,old[-2:]))==[int((hit>=k).sum()) for k in (4,5)]
                H=dist(T);A.append(H)
                assert H[0]>=cases[0][0]
                o=[int((hit>=3).sum()),int((np.isin(split(T),h[i+1,:6]).sum(1)>=3).sum())]
                obs.append(o);rows.append([label,seed,701+i,mx,*H,*o])
        A=np.array(A)/N;obs=np.array(obs)
        z=np.c_[1-A[:,0],A[:,2:].sum(1),obs[:,0]>0,obs[:,0]>=2,(obs[:,1]>0).astype(int)-(obs[:,0]>0)]
        stats.append(z.reshape(4,554,5).mean(0))
        arms[label]=dict(mean=z.mean(0).tolist(),theory=A.mean(0).tolist(),observed=np.bincount(obs[:,0],minlength=6).tolist(),split_observed=np.bincount(obs[:,1],minlength=6).tolist(),split_gain_interval=bootstrap(stats[-1][:,4:])[0])
    assert len(rows)==len(prev)==4432
    with open('replay47.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['arm','seed','round','max_overlap']+[f'ge3_exactly{j}' for j in range(6)]+['observed','split_observed']);w.writerows(rows)
    delta=stats[0]-stats[1]
    r=dict(version='V5.47',scope='701-1254 historical exploratory replay. Split is retrospective only; no new prospective tickets.',N=N,common_0_to_6_counts_by_multiplicity_0_to_5=cases,disjoint_any=1-cases[0][0]/N,disjoint_multi=cases[0][2]/N,expected_winning_tickets=5*one/N,columns=['theory_any','theory_multi','observed_any','observed_multi','split_observed_any_gain'],arms=arms,delta=delta.mean(0).tolist(),block20_95=bootstrap(delta),checks='120 exhaustive small cases, disjoint formula, all first moments and V5.46 hit counts',sha256={f:sha(f) for f in ['three47.py','result_V5_46.json','replay47.csv']})
    Path('result_V5_47.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
