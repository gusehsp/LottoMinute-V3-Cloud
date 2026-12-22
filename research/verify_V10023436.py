"""Historical-only exact mixture of path anchors and joint motifs."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
import verify_V10023419 as base

VERSION=10023436
SEEDS=(23436,33436,43436)
MASS=np.array([.9,.05,.025,.025])
SOURCE_WEIGHTS=np.array([.85/6]*6+[.15])
def destinations():
    dest=np.full((625,45),45,dtype=int)
    for i,path in enumerate(itertools.product(base.MOVES,repeat=4)):
        for n in range(45):
            r,c=divmod(n,7)
            for dr,dc in path:
                r+=dr;c+=dc
                if not(0<=r<7 and 0<=c<7 and r*7+c<45):break
            else:dest[i,n]=r*7+c
    assert np.count_nonzero(dest<45)==18305
    return dest
D=destinations()

def path_signal(prefix):
    past=prefix[-101:]-1
    y=np.zeros((100,46))
    y[np.arange(100)[:,None],past[1:,:6]]=1/6
    y[:,45]=1/45  # invalid paths are uniform
    m=D[:,past[:-1]].transpose(1,0,2)
    scores=(y[np.arange(100)[:,None,None],m]*SOURCE_WEIGHTS).sum(2)
    weights=[]
    for n in (20,50,100):
        v=scores[-n:].sum(0);v=np.exp(v-v.max());weights.append(v/v.sum())
    w=np.mean(weights,axis=0)
    q=np.bincount(D[:,past[-1]].ravel(),weights=(w[:,None]*SOURCE_WEIGHTS).ravel(),minlength=46)
    p=q[:45]+q[45]/45
    assert np.isclose(p.sum(),1)
    return p

def distribution(prefix):
    p=path_signal(prefix)
    motifs=[]
    for pool,w in base.motif_distribution(prefix):
        v=w*np.maximum(45*p[pool-1],1e-12).prod(1)**(.5/pool.shape[1])
        motifs.append((pool,v/v.sum()))
    return [(np.arange(1,46)[:,None],p)]+motifs

def ratio(target,pools,n=45,k=6):
    return base.ratio(target,pools,n=n,choose=k,mass=MASS)

def sample(pools,t):
    picks=np.empty((2,3,5,6),dtype=int)
    for i,s in enumerate(SEEDS):
        for j in range(5):
            rng=np.random.default_rng([s,t,j]);order=rng.permutation(np.arange(1,46))
            arm=rng.choice(4,p=MASS)
            motif=np.array([],dtype=int)
            if arm: 
                m,w=pools[arm-1];motif=m[rng.choice(len(m),p=w)]
            picks[0,i,j]=np.sort(np.r_[motif,order[~np.isin(order,motif)][:6-len(motif)]])
            picks[1,i,j]=np.sort(order[:6])
    assert np.all(np.diff(picks,axis=-1)>0)
    return picks

def run(path):
    # Exhaustive normalization in a smaller universe with identical mixture math.
    tiny=[(np.array([[1],[2]]),np.array([.6,.4])),(np.array([[1,2,3]]),np.ones(1)),(np.array([[1,2,3,4]]),np.ones(1))]
    assert np.isclose(np.mean([ratio(x,tiny,8,6) for x in itertools.combinations(range(1,9),6)]),1)
    a=base.read_history(path);counts=np.zeros((2,3,5),int);totals=np.zeros((2,3),int);events=[[set(),set()] for _ in range(2)];rows=[]
    for t in range(900,1254):
        p=distribution(a[:t]);alt=a.copy();alt[t:]=46-alt[t:];q=distribution(alt[:t])
        assert all(np.array_equal(x,u) and np.array_equal(y,v) for (x,y),(u,v) in zip(p,q))
        z=sample(p,t);assert np.array_equal(z,sample(q,t))
        h=np.isin(z,a[t,:6]).sum(-1);b=(z==a[t,6]).any(-1)
        m=np.stack([h==6,(h==5)&b,h>=5,h>=4,(h==4)&b],-1)
        counts+=m.sum(2);totals+=h.sum(2)
        for arm,i,j in zip(*np.where(h>=5)):
            key=(t+1,tuple(map(int,z[arm,i,j])));events[arm][0].add(key)
            if h[arm,i,j]==6 or b[arm,i,j]:events[arm][1].add(key)
        rows.append(dict(round=t+1,totals=h.sum(2).tolist(),metrics=m.sum(2).tolist(),log_ratio=float(math.log(ratio(a[t,:6],p)))))
    d=np.array([(np.sum(r['totals'][0])-np.sum(r['totals'][1]))/15 for r in rows])
    p=binomtest(int((d>0).sum()),int((d!=0).sum()),alternative='greater').pvalue if (d!=0).any() else 1
    rng=np.random.default_rng(23436);idx=(rng.integers(0,len(d),(10000,36,1))+np.arange(10))%len(d);ci=np.quantile(d[idx].reshape(10000,-1)[:,:len(d)].mean(1),[.025,.975])
    return dict(version=VERSION,classification='reused historical exploration',arms=['joint_path_motif','uniform'],seeds=SEEDS,mass=MASS.tolist(),rounds=[901,1254],n_per_arm=5310,counts=counts.sum(1).tolist(),counts_by_seed=counts.tolist(),mean_matches=(totals.sum(1)/5310).tolist(),mean_by_seed=(totals/1770).tolist(),mean_difference=float(d.mean()),unique=[[len(s) for s in e] for e in events],unique_events=[[sorted(s) for s in e] for e in events],log_gain=float(np.mean([r['log_ratio'] for r in rows])),ci=ci.tolist(),p=p,provisional_adjusted_p=min(1,p*4253),provisional_test_count=4253,leakage_rounds=354,leakage_tickets=10620,normalization_test='passed exhaustive small universe',source_sha=base.sha(path),code_sha=base.sha(__file__),dependency_sha=base.sha(base.__file__),rows=rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('history',type=Path);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    result=run(args.history);args.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
