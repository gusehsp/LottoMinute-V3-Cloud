from overlap45 import common
from predict43 import history
from joint_V5_42 import *
from functools import lru_cache
@lru_cache(None)
def indices(n,k):
    return np.array(list(combinations(range(n),k)),dtype=int)
def coverage(T,n=45):
    bits=1<<np.arange(n);tickets=bits[T].sum(1)
    assert all(int(x).bit_count()==6 for x in tickets)
    H=np.zeros((2,6),dtype=int)
    for i,t in enumerate(tickets):
        inside=bits[(t&bits)!=0];outside=bits[(t&bits)==0]
        for m in [4,5,6]:
            a=inside[indices(6,m)].sum(1)
            b=outside[indices(n-6,6-m)].sum(1)
            orig=(a[:,None]|b).ravel()
            for j,k in enumerate([4,5]):
                if m<k:continue
                y=orig
                # Credit each qualifying draw to its first qualifying ticket only.
                mult=np.ones(len(y),dtype=np.int8)
                for l,u in enumerate(tickets):
                    if l==i or int(t&u).bit_count()<2*k-6:continue
                    hit=np.bitwise_count(y&u)>=k
                    if l<i:y=y[~hit];mult=mult[~hit]
                    else:mult+=hit
                H[j]+=np.bincount(mult,minlength=6)
    H[:,0]=comb(n,6)-H.sum(1)
    for j,k in enumerate([4,5]):
        one=sum(comb(6,m)*comb(n-6,6-m) for m in range(k,7))
        assert H[j]@np.arange(6)==5*one,(n,k,H,one,T)
        mx=max(int(t&u).bit_count() for t,u in combinations(tickets,2))
        assert (H[j,1:].sum()==5*one)==(mx<2*k-6)
    return H
def check():
    g=np.random.default_rng(546)
    for n in [8,10,12]:
        X=np.array(list(combinations(range(n),6)))
        for _ in range(40):
            T=g.random((5,n)).argsort(1)[:,:6]
            hits=(X[:,None,:,None]==T[None,:,None,:]).any(3).sum(2)
            np.testing.assert_array_equal(coverage(T,n),[np.bincount((hits>=k).sum(1),minlength=6) for k in [4,5]])
def run():
    check()
    base=json.loads(Path('result_V5_45.json').read_text())
    for f,d in base['sha256'].items():assert sha(f)==d
    prev=list(csv.reader(open('replay45.csv')))[1:]
    h=history();q=signals(h[:-1]);N=comb(45,6);rows=[];arms={};stats=[]
    cases=[coverage(np.array(common(k))) for k in range(7)]
    cap=cases[0][:,1:].sum(1)
    for arm,label in enumerate(['model','uniform']):
        A=[];obs=[]
        for seed in range(542800+10*arm,542804+10*arm):
            g=np.random.default_rng(seed);Q=np.repeat(q,5,axis=0)
            x=sample(Q,g) if not arm else g.random(Q.shape).argsort(1)[:,:6]
            for i,T in enumerate(x.reshape(-1,5,6)):
                mx=max(len(set(t)&set(u)) for t,u in combinations(T,2))
                assert prev[len(rows)][:4]==[label,str(seed),str(i+701),str(mx)]
                H=coverage(T);A.append(H)
                hit=np.isin(T,h[i+1,:6]).sum(1)
                o=[int((hit>=k).sum()) for k in [4,5]];obs.append(o)
                rows.append([label,seed,i+701,mx,*H.ravel(),*o])
        A=np.array(A);obs=np.array(obs);u=N-A[:,:,0]
        stats.append(np.c_[u/N,obs>0].reshape(4,554,4).mean(0))
        arms[label]=dict(max_coverage=(u==cap).sum(0).tolist(),mean_prob=(u.mean(0)/N).tolist(),multi_prob=(A[:,:,2:].sum(2).mean(0)/N).tolist(),observed_bundles=(obs>0).sum(0).tolist(),observed_tickets=obs.sum(0).tolist())
    assert len(rows)==len(prev)==4432
    with open('replay46.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['arm','seed','round','max_overlap']+[f'ge{k}_exactly{m}' for k in [4,5] for m in range(6)]+['actual_ge4','actual_ge5']);w.writerows(rows)
    delta=stats[0]-stats[1]
    r=dict(version='V5.46',scope='701-1254 reused. Each row is a five-ticket bundle. Fair main draws, no bonus. No new independent scores.',order=['ge4','ge5'],N=N,common_0_to_6_counts_by_multiplicity_0_to_5=np.array(cases).tolist(),cap_counts=cap.tolist(),cap_probability=(cap/N).tolist(),one_in=(N/cap).tolist(),arms=arms,delta_columns=['coverage4','coverage5','observed4','observed5'],delta=delta.mean(0).tolist(),descriptive_block20_95=bootstrap(delta),checks='120 exhaustive small cases, all rows vs V5.45 identifiers and overlap, first moments and overlap thresholds',sha256={f:sha(f) for f in ['coverage46.py','overlap45.py','joint_V5_42.py','predict43.py','history_1254.csv','replay45.csv','result_V5_45.json','replay46.csv']})
    Path('result_V5_46.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
