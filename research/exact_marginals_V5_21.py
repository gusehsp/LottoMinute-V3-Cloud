"""V5.21: exact expected match/rank distributions, not lottery predictions.
Reused historical draws 901–1254; V5.20 mixture and uniform reference.
No prospective tickets rendered, no new local checkpoint version.
"""
import argparse, itertools, json, math
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.stats import binomtest
import adaptive_bayes_V5_20 as previous
import verify_V10023419 as base
import verify_V10023436 as prior

def C(n,k): return math.comb(n,k) if 0<=k<=n else 0

@lru_cache(None)
def completion(n, win, ticket, r, h, b):
    """P(main match total, bonus hit | motif size and outcome overlap)."""
    out=np.zeros((win+1,2))
    choose=ticket-r;den=C(n-r,choose)
    neutral=n-win-1-(r-h-b)
    for x in range(win-h+1):
        for y in range(2-b):
            if x+h<=win:
                out[h+x,b+y]+=C(win-h,x)*C(1-b,y)*C(neutral,choose-x-y)/den
    assert np.isclose(out.sum(),1)
    return out

def exact_pool(target,bonus,pool,w):
    assert np.isclose(np.sum(w),1)
    r=pool.shape[1];h=np.isin(pool,target).sum(1);b=np.any(pool==bonus,axis=1).astype(int)
    mass=np.bincount(h*2+b,weights=w,minlength=2*(r+1))
    out=np.zeros((7,2))
    for j,x in enumerate(mass):
        if x:out+=x*completion(45,6,6,r,j//2,j%2)
    assert np.isclose(out.sum(),1)
    return out

def metrics(p):
    return np.array([(p.sum(1)*np.arange(7)).sum(),p[6].sum(),p[5,1],p[5:].sum(),p[4:].sum(),p[4,1]])

def test():
    # Exact small-universe enumeration with several conditioned motifs.
    for motif in [(),(1,),(1,4),(1,4,8)]:
        n,win,ticket=8,3,4;target={1,2,3};bonus=4
        remaining=set(range(1,n+1))-set(motif);out=np.zeros((win+1,2))
        combos=list(itertools.combinations(remaining,ticket-len(motif)))
        for fill in combos:
            s=set(motif)|set(fill);out[len(s&target),int(bonus in s)]+=1/len(combos)
        assert np.allclose(out,completion(n,win,ticket,len(motif),len(set(motif)&target),int(bonus in motif)))
    p=completion(45,6,6,0,0,0)
    assert np.isclose(metrics(p)[0],.8) and np.isclose(p[6].sum(),1/C(45,6)) and np.isclose(p[5,1],6/C(45,6))

def run(path,previous_result):
    test();a=base.read_history(path)
    scores=np.full((len(a),4),np.nan);rows=[];uniform=completion(45,6,6,0,0,0);fair=metrics(uniform)
    old=json.loads(Path(previous_result).read_text())
    assert old['source_sha']==base.sha(path) and old['code_sha']==base.sha(previous.__file__)
    lookup={x['round']:x for x in old['details']}
    for t in range(800,1254):
        pools=prior.distribution(a[:t]);r=previous.likelihood_ratios(a[t,:6],pools)
        if t>=900:
            m=previous.mass(scores,t);assert np.allclose(m,lookup[t+1]['mass'],rtol=0,atol=1e-14)
            altered=a.copy();altered[t:]=46-altered[t:]
            q=prior.distribution(altered[:t]);assert all(np.array_equal(x,u) and np.array_equal(y,v) for (x,y),(u,v) in zip(pools,q))
            changed_scores=scores.copy();changed_scores[t:]=999;assert np.array_equal(m,previous.mass(changed_scores,t))
            components=np.stack([uniform]+[exact_pool(a[t,:6],a[t,6],p,w) for p,w in pools])
            adaptive=np.einsum('i,ihb->hb',m,components);fixed=np.einsum('i,ihb->hb',prior.MASS,components)
            for p in [adaptive,fixed]:assert np.isclose(p.sum(),1) and (p>=0).all()
            assert np.isclose(adaptive[6].sum()/uniform[6].sum(),m@r,rtol=1e-11)
            assert np.isclose(np.log(m@r),lookup[t+1]['log_gain'],rtol=0,atol=1e-13)
            rows.append(dict(round=t+1,adaptive=metrics(adaptive).tolist(),fixed=metrics(fixed).tolist(),log_ratio=float(np.log(m@r)),fixed_log_ratio=float(np.log(prior.MASS@r))))
        scores[t]=np.log(.9+.1*r)
    ad=np.array([x['adaptive'] for x in rows]);fx=np.array([x['fixed'] for x in rows]);d=ad[:,0]-fair[0]
    rng=np.random.default_rng(521);idx=(rng.integers(0,len(d),(10000,36,1))+np.arange(10))%len(d);ci=np.quantile(d[idx].reshape(10000,-1)[:,:len(d)].mean(1),[.025,.975])
    return dict(version='V5.21',classification='reused historical exploration, analytical expectation; no new sampled tickets, no prospective verification',rounds=[901,1254],round_count=len(rows),metrics=['mean_main','first','second','five_or_more','four_or_more','four_and_bonus'],adaptive_per_ticket=ad.mean(0).tolist(),fixed_per_ticket=fx.mean(0).tolist(),uniform_per_ticket=fair.tolist(),expected_counts_for_5310_equivalent={'adaptive':(ad.sum(0)*15).tolist(),'fixed':(fx.sum(0)*15).tolist(),'uniform':(fair*len(rows)*15).tolist()},expected_mean_difference=float(d.mean()),descriptive_block_ci=ci.tolist(),mean_log_gain=float(np.mean([x['log_ratio'] for x in rows])),fixed_mean_log_gain=float(np.mean([x['fixed_log_ratio'] for x in rows])),leakage_rounds=len(rows),v520_reproduced_mass_and_log_ratio=len(rows),small_universe_tests=4,source_sha=base.sha(path),code_sha=base.sha(__file__),previous_result_sha=base.sha(previous_result),dependency_shas={Path(x.__file__).name:base.sha(x.__file__) for x in (base,prior,previous)},rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('history');p.add_argument('previous_result');p.add_argument('--out',required=True);a=p.parse_args();r=run(a.history,a.previous_result);Path(a.out).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
