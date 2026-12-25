"""V5.41: proper four-family anchor mixtures, static and block-reset.
Synthetic injected biases are not claims about the real lottery.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,itertools,math,json,hashlib,sys,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t

N=45; DRAW=6; K=(1,2,3,4); WARM=700; H=1000; BLOCK=200; REPS=24
RHO=np.array([.002,.005,.01,.02,.05,.1,.3])
PRIOR_U=.2; THRESH=math.log(20)
GRID=np.arange(49,H,50)
P0=DRAW/N
M={k:math.comb(N,k) for k in K}
IX={k:np.array(list(itertools.combinations(range(DRAW),k))) for k in K}
RANK=np.array([[math.comb(n,j) if n>=j else 0 for n in range(N)] for j in range(5)])
ANCH={}
for k in K:
    a=np.array(list(itertools.combinations(range(N),k)),dtype=np.int16)
    b=np.empty_like(a);b[RANK[np.arange(1,k+1),a].sum(1)]=a;ANCH[k]=b
MISS=np.log1p(-RHO)
DELTA={k:np.log(1-RHO+RHO*M[k]/math.comb(DRAW,k))-MISS for k in K}
# Each expert uses one fixed motif A, with probability rho forcing it into an
# otherwise uniformly completed six-set. Relative to uniform: (1-rho)+rho*1{A subset D}/P0(A subset D).
def ids(h,k):
    a=np.sort(h[:,:DRAW],axis=1)[:,IX[k]]
    return RANK[np.arange(1,k+1),a].sum(-1)
def family_path(ii,k):
    # Stable sort gives the exact prior count for every occurrence of each motif.
    T,width=ii.shape
    flat=ii.ravel();order=np.argsort(flat,kind='stable');s=flat[order]
    starts=np.r_[True,s[1:]!=s[:-1]]
    prev_sorted=np.arange(len(s))-np.maximum.accumulate(np.where(starts,np.arange(len(s)),0))
    prev=np.empty_like(prev_sorted);prev[order]=prev_sorted
    hist=np.zeros((T+1,int(prev.max())+2),dtype=np.int32);hist[0,0]=M[k]
    row=np.repeat(np.arange(1,T+1),width)
    np.add.at(hist,(row,prev),-1);np.add.at(hist,(row,prev+1),1)
    hist=np.cumsum(hist,axis=0)
    assert (hist>=0).all() and np.all(hist.sum(1)==M[k])
    with np.errstate(divide='ignore'): lh=np.log(hist)
    v=lh[:,:,None]+np.arange(T+1)[:,None,None]*MISS+np.arange(hist.shape[1])[None,:,None]*DELTA[k]
    return logsumexp(v,axis=(1,2))-math.log(M[k]*len(RHO))
def path_matrix(ii):
    return np.stack([family_path(ii[k],k) for k in K])
def mixture(fp,which):
    return np.logaddexp(math.log(PRIOR_U),math.log((1-PRIOR_U)/len(which))+logsumexp(fp[which],axis=0))
def block_paths(ii):
    T=len(ii[1]);out=np.zeros(T+1);local=[]
    for a in range(0,T,BLOCK):
        b=min(a+BLOCK,T)
        f=path_matrix({k:ii[k][a:b] for k in K})
        e=mixture(f,list(range(4)));out[a:b+1]=out[a]+e
        local.append(f)
    return out,local

def family_marg(ii,k):
    # exact posterior over strengths and all anchors, including unseen zero-count motifs.
    T=len(ii);unique,cnt=np.unique(ii.ravel(),return_counts=True)
    logw=cnt[:,None]*DELTA[k]+T*MISS
    unseen=M[k]-len(unique)
    z=np.logaddexp(logsumexp(logw,axis=0),math.log(unseen)+T*MISS if unseen else -np.inf)
    lz=logsumexp(z)
    # Each unseen anchor contributes exp(T*MISS), and seen anchors replace that weight.
    b=np.exp(T*MISS-lz);w=np.exp(logw-lz)
    excess=((w-b)*RHO).sum(1)
    anchor_weight=np.full(N,math.comb(N-1,k-1)*np.dot(b,RHO))
    anchor_weight+=np.bincount(ANCH[k][unique].ravel(),weights=np.repeat(excess,k),minlength=N)
    expected_rho=float(np.dot(np.exp(z-lz),RHO))
    p=P0+((DRAW-k)/(N-k)-P0)*expected_rho+(1-(DRAW-k)/(N-k))*anchor_weight
    np.testing.assert_allclose(p.sum(),DRAW,atol=1e-8)
    assert np.all((p>=0)&(p<=1))
    return p,float(lz-math.log(M[k]*len(RHO)))
def mixed_marg(ii,which):
    v=[family_marg(ii[K[j]],K[j]) for j in which]
    logw=np.array([math.log(PRIOR_U)]+[math.log((1-PRIOR_U)/len(which))+x[1] for x in v])
    w=np.exp(logw-logsumexp(logw))
    p=w[0]*P0+sum(w[j+1]*x[0] for j,x in enumerate(v))
    return p
def hidden_prob(l):
    # Geometric prior state model; no current-outcome gate. Given previous data,
    # use only predicted probability of active state; then update after scoring.
    a=1/300;b=1/200;p=a/(a+b);out=[]
    for x in l:
        out.append(p)
        r=math.exp(x);p=a+(1-a-b)*p*r/(1+p*(r-1))
    return np.array(out)
NAMES=['uniform','triple_gate','multi_static_gate','multi_block_gate','multi_ensemble_gate','multi_ensemble_state']
def evaluate(h,check=False,brier=True):
    d=h[WARM:];T=len(d);ii={k:ids(d,k) for k in K}
    f=path_matrix(ii);tr=mixture(f,[2]);st=mixture(f,list(range(4)))
    bl,local=block_paths(ii)
    ens=np.logaddexp(st,bl)-math.log(2)
    paths=np.stack([tr,st,bl,ens])
    l=np.diff(paths,axis=1)
    allowed=paths[:,:-1]>=THRESH
    p=hidden_prob(l[3])
    gates=np.vstack([allowed.astype(float),allowed[3]*p])
    l5=np.vstack([l,l[3]])
    g=np.vstack([np.zeros(T),np.log1p(gates*np.expm1(l5))])
    # Ungated bank evidence uses normalized one-step forecasts; gates are past-only.
    assert np.isfinite(g).all()
    bs=[];grid=GRID[GRID<T]
    if brier:
        for t in grid:
            z={k:ii[k][:t] for k in K};a=(t//BLOCK)*BLOCK
            zlocal={k:ii[k][a:t] for k in K}
            x=mixed_marg(z,[2]);y=mixed_marg(z,list(range(4)));v=mixed_marg(zlocal,list(range(4)))
            q=math.exp(st[t]-np.logaddexp(st[t],bl[t]));r=q*y+(1-q)*v
            probs=np.vstack([np.full(N,P0),P0+gates[:,t,None]*(np.stack([x,y,v,r,r])-P0)])
            np.testing.assert_allclose(probs.sum(1),DRAW,atol=1e-8)
            truth=np.zeros(N);truth[d[t,:DRAW]]=1
            bs.append(((truth-P0)**2).mean()-((truth-probs)**2).mean(axis=1))
    if check:
        for t in (0,1,min(49,T),T):
            for j,k in enumerate(K):
                _,val=family_marg(ii[k][:t],k)
                np.testing.assert_allclose(val,f[j,t],rtol=0,atol=1e-9)
    return dict(g=g,b=np.array(bs).T if brier else None,paths=paths,gates=gates,grid=grid)
def read_history(p):
    with p.open(encoding='utf-8-sig') as f:
        a=np.array(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
    assert np.array_equal(a[:,0],np.arange(1,1255));assert np.all((a[:,1:]>=1)&(a[:,1:]<=45))
    assert np.all(np.diff(np.sort(a[:,1:],axis=1),axis=1)>0)
    return a[:,1:]-1
def synth(seed,segments):
    rng=np.random.default_rng(seed)
    order=np.argsort(rng.random((WARM+H,N)),axis=1)
    h=order[:,:7].copy()
    for a,b,k,rho in segments:
        core=rng.choice(N,k,replace=False)
        for t in np.flatnonzero(rng.random(b-a)<rho)+WARM+a:
            remain=order[t][~np.isin(order[t],core)]
            h[t,:DRAW]=np.r_[core,remain[:DRAW-k]];h[t,DRAW]=remain[DRAW-k]
    return h
SCENARIOS={
'fair':[], 'single_20pct':[(0,H,1,.2)],'pair_5pct':[(0,H,2,.05)],
'triple_2pct':[(0,H,3,.02)],'quad_2pct':[(0,H,4,.02)],
'late_pair_10pct':[(500,H,2,.1)],'transient_quad_5pct':[(400,500,4,.05)],
'family_switch':[(200,400,1,.2),(650,850,4,.05)],
'unsupported_five_1pct':[(0,H,5,.01)]
}
def interval(x,alpha=.05):
    x=np.asarray(x);n=len(x);m=float(x.mean());hw=float(student_t.ppf(1-alpha/2,n-1)*x.std(ddof=1)/math.sqrt(n)) if n>1 else 0.
    return [m,m-hw,m+hw]
def crossing(p):
    a=np.flatnonzero(p[1:]>=THRESH);return int(a[0]+1) if a.size else None
def summary(recs,segments):
    g=np.stack([r['g'] for r in recs]);b=np.stack([r['b'] for r in recs])
    T=g.shape[-1];active=np.zeros(T,bool)
    for a,z,_,_ in segments:active[a:z]=True
    phases={'all':np.ones(T,bool),'active':active,'inactive':~active}
    out={}
    for n,mask in phases.items():
        if not mask.any():continue
        keep=mask[recs[0]['grid']]
        out[n]={}
        for j,m in enumerate(NAMES):
            logscore=g[:,j,mask].mean(1); paired=logscore-g[:,1,mask].mean(1)
            out[n][m]={'log_gain_mean_ci95':interval(logscore),'paired_vs_triple_mean_ci95':interval(paired),'paired_vs_triple_Bonferroni_9_scenarios':interval(paired,.05/len(SCENARIOS)),'brier_gain_mean_ci95':interval(b[:,j,keep].mean(1)) if keep.any() else None}
    out['detections']={}
    for j,n in enumerate(['triple','static','block','ensemble']):
        xs=[crossing(r['paths'][j]) for r in recs]
        ds=[x for x in xs if x is not None]
        out['detections'][n]={'ever':len(ds),'during_active':int(sum(active[x-1] for x in ds)),'median_first_crossing_detected_only':float(np.median(ds)) if ds else None}
    return out

def check_normalization():
    # All draws in 9 choose 6; all anchor motifs k=1..4, both normalized
    # expert expectation and posterior-mixture predictive margin.
    from fractions import Fraction
    draws=list(itertools.combinations(range(9),6))
    for k in K:
        anchors=list(itertools.combinations(range(9),k));p=Fraction(math.comb(6,k),math.comb(9,k))
        for aa in anchors:
            r=[Fraction(9,10)+Fraction(1,10)/p*(set(aa)<=set(d)) for d in draws]
            assert sum(r)/len(r)==1
    # First full lottery observation has ratio 1 under exchangeable uniform motif prior.
    h=synth(541001,[]);f=path_matrix({k:ids(h[WARM:WARM+2],k) for k in K})
    np.testing.assert_allclose(f[:,0:2],0,atol=1e-10)
    for k in K:
        p,e=family_marg(ids(h[WARM:WARM+1],k),k)
        np.testing.assert_allclose(e,0,atol=1e-10);np.testing.assert_allclose(p.sum(),6,atol=1e-9)

def historical_virtual(h,real):
    # Predetermined independent seeds, 5 distinct random tickets each round.
    # Only executed if the gate stays off; research and control then both sample uniform.
    # These are historical virtual combinations, NOT future registrations.
    assert np.count_nonzero(real['gates'][-2])==0
    out={};records={}
    for arm,base in [('research',541900),('control',542000)]:
        metrics=dict(tickets=0,total_match=0,ge4=0,ge5=0,four_bonus=0,second=0,first=0)
        events=set();per_round=[]
        for seed in range(base,base+4):
            rng=np.random.default_rng(seed)
            for t,row in enumerate(h[WARM:]):
                seen=set();rscore=[]
                while len(seen)<5:
                    ticket=tuple(sorted(rng.choice(N,DRAW,replace=False).tolist()))
                    if ticket in seen:continue
                    seen.add(ticket);hit=len(set(ticket)&set(row[:6]));bonus=int(row[6] in ticket)
                    metrics['tickets']+=1;metrics['total_match']+=hit
                    metrics['ge4']+=hit>=4;metrics['ge5']+=hit>=5
                    metrics['four_bonus']+=(hit==4 and bonus)
                    metrics['second']+=(hit==5 and bonus);metrics['first']+=hit==6
                    if hit>=5:events.add((WARM+t+1,ticket,hit,bonus))
                    rscore.append(hit)
                per_round.append([seed,WARM+t+1,float(np.mean(rscore)),max(rscore)])
        metrics['mean_match']=metrics['total_match']/metrics['tickets'];metrics['unique_5plus']=len(events)
        metrics['unique_2plus']=sum(x[2]==6 or x[2]==5 and x[3] for x in events)
        out[arm]=metrics;records[arm]=per_round
    return out,records

def main():
    P=Path(sys.argv[1] if len(sys.argv)>1 else '.')
    t0=time.monotonic();check_normalization()
    h=read_history(P/'history_1254.csv');real=evaluate(h,True)
    for t in [100,250,450]:
        alt=h.copy();alt[WARM+t:]=(alt[WARM+t:]+13)%45
        x=evaluate(alt,brier=False)
        np.testing.assert_allclose(real['paths'][:,:t+1],x['paths'][:,:t+1],rtol=0,atol=1e-9)
        np.testing.assert_allclose(real['gates'][:,:t+1],x['gates'][:,:t+1],rtol=0,atol=1e-9)
    print('normalization, sparse marginals, historical and future mutation tests passed',flush=True)
    print('historical gates',real['gates'].sum(1),flush=True)
    virt,sc=historical_virtual(h,real)
    summ={};rows=[];labels=[];seeds=[]
    for i,(name,segments) in enumerate(SCENARIOS.items()):
        rec=[]
        for j in range(REPS):
            seed=541100+100*i+j
            rec.append(evaluate(synth(seed,segments)))
            seeds.append(seed);labels.append(name)
        rows+=rec;summ[name]=summary(rec,segments)
        print(name, {a:round(v['log_gain_mean_ci95'][0],7) for a,v in summ[name]['all'].items()}, {a:v['ever'] for a,v in summ[name]['detections'].items()},flush=True)
    res={'version':'V5.41','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'history_sha256':hashlib.sha256((P/'history_1254.csv').read_bytes()).hexdigest(),
    'models':NAMES,'families':M,'strengths':RHO.tolist(),'uniform_prior':PRIOR_U,'block_length':BLOCK,
    'prospective_registration_modified':False,'historical_reused_descriptive':{'rounds':'701–1254','draws':len(h)-WARM,'mean_log_gain':dict(zip(NAMES,real['g'].mean(1).tolist())),'final_e':dict(zip(['triple','static','block','ensemble'],np.exp(real['paths'][:,-1]).tolist())),'mean_brier_gain':dict(zip(NAMES,real['b'].mean(1).tolist())),'virtual':virt},
    'synthetic':{'conditions':SCENARIOS,'histories':len(rows),'draws':len(rows)*(WARM+H),'scored':len(rows)*H,'brier_scored':len(rows)*len(GRID),'seed_formula':'541100+100*i+j','per_condition':REPS,'summary':summ},
    'checks':['small-universe exact normalization all motifs k1-4','first-step uniform exchangeability','full posterior marginal/likelihood agreement at four historical times','3 future mutations','each marginal sums to six','source history contiguous and rows valid'],
    'limitations':'New synthetic paths only; static and 200-draw reset banks differ from V5.40, not a direct reproduction; single predefined reference triple family; 24 histories per artificial condition, paired t intervals across histories, 9-scenario correction applies only to primary ensemble-vs-triple all-period comparisons. No global historical multiplicity claim. The four-family anchor model excludes 625 paths and bonus prediction in this run; synthetic biases are deliberately artificial. No demonstrated future predictive edge. Historical virtual draws are uniform in both arms if ensemble gate does not activate. The historical research seed range overlaps the unsupported synthetic scenario seed range; within each experiment arms/replicates are distinct, and historical scores are not pooled with synthetic results.',
    'elapsed_seconds':round(time.monotonic()-t0,3)}
    (P/'summary_V5_41.json').write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n')
    (P/'historical_round_scores_V5_41.json').write_text(json.dumps(sc,separators=(',',':'))+'\n')
    np.savez_compressed(P/'paths_V5_41.npz',synthetic_log=np.stack([r['g'] for r in rows]),synthetic_brier=np.stack([r['b'] for r in rows]),synthetic_log_e=np.stack([r['paths'] for r in rows]),synthetic_gate=np.stack([r['gates'] for r in rows]),scenarios=np.array(labels),seeds=np.array(seeds),historical_log=real['g'],historical_brier=real['b'],historical_log_e=real['paths'],historical_gates=real['gates'],models=np.array(NAMES))
    print('complete',res['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
