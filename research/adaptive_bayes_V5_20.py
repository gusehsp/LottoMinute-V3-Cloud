"""V5.20 standalone exploratory audit; no prospective tickets generated.
Parent: V5.19 source; archived V10023438 input. Not a replacement for V10023443.
"""
import argparse, json, math, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
import verify_V10023419 as base
import verify_V10023436 as prior

SEEDS=(52020261224,52020261225,52020261226)
WINDOWS=(20,50,100)
# Fixed before execution. 4 model experts, including a uniform expert.
# Outer shrinkage keeps at least 90% uniform mass.
PRIOR=np.array([.7,.1,.1,.1])
def likelihood_ratios(target,pools):
    return np.array([1.0]+[base.ratio(target,[pool],mass=(0,1)) for pool in pools])
def mass(scores,t):
    assert t>=100
    z=np.stack([np.log(PRIOR)+scores[t-n:t].sum(0) for n in WINDOWS])
    assert np.isfinite(z).all()
    z=np.exp(z-z.max(1,keepdims=True));w=(z/z.sum(1,keepdims=True)).mean(0)
    m=.1*w;m[0]+=.9;assert np.isclose(m.sum(),1) and m[0]>=.9
    return m
def picks(pools,m,t):
    z=np.empty((2,3,5,6),int)
    for i,s in enumerate(SEEDS):
        for j in range(5):
            rng=np.random.default_rng([s,t,j])
            order=rng.permutation(np.arange(1,46));a=rng.choice(4,p=m)
            motif=np.array([],int)
            if a:
                pool,w=pools[a-1];motif=pool[rng.choice(len(pool),p=w)]
            z[0,i,j]=np.sort(np.r_[motif,order[~np.isin(order,motif)][:6-len(motif)]])
            z[1,i,j]=np.sort(order[:6])
    assert (np.diff(z,axis=-1)>0).all()
    return z
def run(path):
    base.self_test()
    a=base.read_history(path);scores=np.full((len(a),4),np.nan)
    totals=np.zeros((2,3),int);counts=np.zeros((2,3,5),int);details=[];events=[[set(),set()] for _ in range(2)]
    for t in range(800,1254):
        pools=prior.distribution(a[:t])
        r=likelihood_ratios(a[t,:6],pools)
        # Only earlier completed draws are available when mixture weights are chosen.
        if t>=900:
            m=mass(scores,t);future=scores.copy();future[t:]=999
            assert np.array_equal(m,mass(future,t))
            changed=a.copy();changed[t:]=46-changed[t:]
            q=prior.distribution(changed[:t]);assert all(np.array_equal(x,u) and np.array_equal(y,v) for (x,y),(u,v) in zip(pools,q))
            z=picks(pools,m,t);assert np.array_equal(z,picks(q,mass(future,t),t))
            h=np.isin(z,a[t,:6]).sum(-1);b=(z==a[t,6]).any(-1)
            metric=np.stack([h==6,(h==5)&b,h>=5,h>=4,(h==4)&b],-1)
            counts+=metric.sum(2);totals+=h.sum(2)
            for arm,i,j in zip(*np.where(h>=5)):
                key=(t+1,tuple(map(int,z[arm,i,j])));events[arm][0].add(key)
                if h[arm,i,j]==6 or b[arm,i,j]:events[arm][1].add(key)
            details.append(dict(round=t+1,totals=h.sum(2).tolist(),metrics=metric.sum(2).tolist(),mass=m.tolist(),log_gain=float(np.log(m@r))))
        scores[t]=np.log(.9+.1*r)
    d=np.array([(np.sum(x['totals'][0])-np.sum(x['totals'][1]))/15 for x in details])
    nonzero=int((d!=0).sum());p=binomtest(int((d>0).sum()),nonzero,alternative='greater').pvalue if nonzero else 1.
    rng=np.random.default_rng(520);idx=(rng.integers(0,len(d),(10000,36,1))+np.arange(10))%len(d);ci=np.quantile(d[idx].reshape(10000,-1)[:,:len(d)].mean(1),[.025,.975])
    return dict(version='V5.20',classification='reused historical exploration; separate audit based on accessible V10023438, not replacement for reported V10023443',seeds=SEEDS,rounds=[901,1254],n_per_arm=5310,counts=counts.sum(1).tolist(),mean_matches=(totals.sum(1)/5310).tolist(),mean_by_seed=(totals/1770).tolist(),mean_difference=float(d.mean()),unique_five_and_second_plus=[[len(s) for s in e] for e in events],ci=ci.tolist(),p=p,provisional_adjusted_p=min(1,p*4261),provisional_test_count=4261,mean_log_gain=float(np.mean([x['log_gain'] for x in details])),mean_mass=np.mean([x['mass'] for x in details],axis=0).tolist(),leakage_rounds=354,leakage_tickets=10620,source_sha=base.sha(path),code_sha=base.sha(__file__),dependency_shas={Path(m.__file__).name:base.sha(m.__file__) for m in [base,prior]},details=details)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('history',type=Path);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    r=run(args.history);args.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='details'},indent=2))
