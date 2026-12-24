"""Historical-only proper-score audit of exact single/pair inclusion marginals.
V5.22. No future number generation or sampled ticket claims.
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import adaptive_bayes_V5_20 as adaptive
import verify_V10023419 as base
import verify_V10023436 as fixed

def marginals(pool,w,n=45,k=6):
    pool=np.asarray(pool,dtype=int);w=np.asarray(w,float);r=pool.shape[1]
    assert 0<=r<=k<n and np.isclose(w.sum(),1) and np.all(w>=0)
    assert np.all(np.diff(np.sort(pool,axis=1),axis=1)>0)
    a=np.zeros(n);both=np.zeros((n,n))
    for i in range(r):
        np.add.at(a,pool[:,i]-1,w)
        for j in range(i+1,r):
            x,y=pool[:,i]-1,pool[:,j]-1
            np.add.at(both,(x,y),w);np.add.at(both,(y,x),w)
    f=(k-r)/(n-r);g=(k-r)*(k-r-1)/((n-r)*(n-r-1))
    p=a+(1-a)*f
    q=both+f*(a[:,None]+a[None,:]-2*both)+g*(1-a[:,None]-a[None,:]+both)
    np.fill_diagonal(q,0)
    assert np.allclose(q.sum(1),(k-1)*p) and np.isclose(p.sum(),k)
    assert np.all(q>=-1e-12) and np.all(q<=np.minimum(p[:,None],p[None,:])+1e-12)
    return p,q

def self_test():
    for r in (0,1,2,3):
        n,k=8,4
        pool=np.array(list(itertools.combinations(range(1,n+1),r)),int).reshape(-1,r) if r else np.zeros((1,0),int)
        w=np.arange(1,len(pool)+1,dtype=float);w/=w.sum()
        p,q=marginals(pool,w,n,k)
        ep=np.zeros(n);eq=np.zeros((n,n))
        for motif,v in zip(pool,w):
            fills=list(itertools.combinations(sorted(set(range(1,n+1))-set(motif)),k-r))
            for fill in fills:
                z=np.zeros(n);z[np.array([*motif,*fill])-1]=1
                ep+=v/len(fills)*z;eq+=v/len(fills)*np.outer(z,z)
        np.fill_diagonal(eq,0)
        assert np.allclose(ep,p) and np.allclose(eq,q)

def run(path,previous_result):
    self_test();a=base.read_history(path);scores=np.full((len(a),4),np.nan)
    old=json.loads(Path(previous_result).read_text());assert old['source_sha']==base.sha(path)
    lookup={row['round']:row for row in old['rows']}
    p0,q0=marginals(np.zeros((1,0),int),np.ones(1))
    tri=np.triu_indices(45,1);u=np.r_[p0,q0[tri]]
    rows=[]
    for t in range(800,1254):
        pools=fixed.distribution(a[:t]);r=adaptive.likelihood_ratios(a[t,:6],pools)
        if t>=900:
            m=adaptive.mass(scores,t)
            changed=scores.copy();changed[t:]=999
            assert np.array_equal(m,adaptive.mass(changed,t))
            alt=a.copy();alt[t:]=46-alt[t:]
            altp=fixed.distribution(alt[:t])
            assert all(np.array_equal(x,z) and np.array_equal(y,v) for (x,y),(z,v) in zip(pools,altp))
            cp=[(p0,q0)]+[marginals(pool,w) for pool,w in pools]
            probs=np.array([np.r_[p,q[tri]] for p,q in cp])
            forecasts=np.stack([m@probs,fixed.MASS@probs,u])
            y=np.isin(np.arange(1,46),a[t,:6]).astype(float)
            target=np.r_[y,(y[:,None]*y[None,:])[tri]]
            def losses(p):
                d=(p-target)**2
                return [float(d[:45].mean()),float(d[45:].mean())]
            def theoretical_regret(p):
                d=(p-u)**2
                return [float(d[:45].mean()),float(d[45:].mean())]
            check=lookup[t+1]
            assert np.isclose(forecasts[0,:45]@y,check['adaptive'][0],rtol=0,atol=1e-12)
            assert np.isclose(forecasts[1,:45]@y,check['fixed'][0],rtol=0,atol=1e-12)
            rows.append(dict(round=t+1,brier=[losses(p) for p in forecasts],fair_null_expected_regret=[theoretical_regret(p) for p in forecasts]))
        scores[t]=np.log(.9+.1*r)
    b=np.array([x['brier'] for x in rows]);reg=np.array([x['fair_null_expected_regret'] for x in rows])
    # Round is the sampling unit; within-round labels/pairs are not independent.
    d=b[:,:2,:]-b[:,2:3,:];rng=np.random.default_rng(522)
    idx=(rng.integers(0,len(d),(10000,36,1))+np.arange(10))%len(d)
    idx=idx.reshape(10000,-1)[:,:len(d)]
    ci=np.quantile(d[idx].mean(1),[.025,.975],axis=0)
    return dict(version='V5.22',classification='reused historical exploration; proper-score audit only; no new sampled tickets, no prospective predictions',rounds=[901,1254],round_count=len(rows),arms=['adaptive_V5.20','fixed_V5.19','uniform'],metrics=['single_inclusion_brier','pair_inclusion_brier'],mean_brier=b.mean(0).tolist(),difference_model_minus_uniform=d.mean(0).tolist(),descriptive_block_ci=ci.tolist(),fair_null_expected_regret=reg.mean(0).tolist(),leakage_rounds=len(rows),prior_exact_match_expectations_reproduced=2*len(rows),small_universe_enumeration_tests=4,single_pair_probability_consistency='sum 6, pair row sums 5 times marginal',source_sha=base.sha(path),code_sha=base.sha(__file__),previous_result_sha=base.sha(previous_result),dependency_shas={Path(x.__file__).name:base.sha(x.__file__) for x in (base,fixed,adaptive)},rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('history');p.add_argument('previous_result');p.add_argument('--out',required=True);args=p.parse_args();out=run(args.history,args.previous_result);Path(args.out).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
