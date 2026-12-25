from predict43 import history
from joint_V5_42 import *
from collections import Counter
N=comb(45,6)
# To keep all matches below two, selected numbers must have disjoint
# membership masks. Numbers outside all tickets fill the remaining slots.
def low(T,n=45):
    masks=[0]*n
    for j,t in enumerate(T):
        for x in t:masks[x]|=1<<j
    c=Counter(masks);outside=c.pop(0,0)
    dp=Counter({(0,0):1})
    for mask,mult in c.items():
        for (old,k),w in list(dp.items()):
            if not old&mask:dp[old|mask,k+1]+=w*mult
    return comb(outside,6),sum(w*comb(outside,6-k) for (_,k),w in dp.items())
def maxima(T,h):
    return (T[:,:,:,None]==h[1:,None,None,:6]).any(3).sum(2)
def paired(h,q,seed):
    g=np.random.default_rng(seed);Q=np.repeat(q,5,0)
    X=g.random(Q.shape).argsort(1)
    a=(Q.cumsum(1)<g.random((len(Q),1))).sum(1)
    i=np.where(g.random(len(Q))<.1)[0];j=np.argmax(X==a[:,None],1)
    U=X[:,:6].copy().reshape(-1,5,6)
    X[i,0],X[i,j[i]]=X[i,j[i]],X[i,0].copy()
    M=X[:,:6].reshape(-1,5,6)
    np.testing.assert_array_equal(M,sample(Q,np.random.default_rng(seed)).reshape(-1,5,6))
    for T in [M,U]:
        codes=(1<<T).sum(2)
        assert (np.diff(np.sort(codes),axis=1)!=0).all()
    return maxima(M,h).max(1)-maxima(U,h).max(1)
def run():
    for f,d in json.loads(Path('manifest47.json').read_text())['sha256'].items():assert sha(f)==d
    g=np.random.default_rng(548)
    for n in [9,13,16]:
        X=np.array(list(combinations(range(n),6)))
        for _ in range(12):
            T=g.random((5,n)).argsort(1)[:,:6]
            m=(X[:,None,:,None]==T[None,:,None,:]).any(3).sum(2).max(1)
            assert low(T,n)==((m==0).sum(),(m<=1).sum())
    h=history();q=signals(h[:-1]);prior=[list(csv.reader(open('replay%d.csv'%i)))[1:] for i in [46,47]]
    rows=[];arms={};stats=[]
    for arm,label in enumerate(['model','uniform']):
        P=[];Y=[]
        for seed in range(542800+10*arm,542804+10*arm):
            g=np.random.default_rng(seed);Q=np.repeat(q,5,axis=0)
            x=sample(Q,g) if not arm else g.random(Q.shape).argsort(1)[:,:6]
            tickets=x.reshape(-1,5,6);hits=maxima(tickets,h)
            for i,T in enumerate(tickets):
                a,b=[s[len(rows)] for s in prior]
                assert a[:3]==b[:3]==[label,str(seed),str(i+701)]
                assert [int(b[-2]),int(a[-2]),int(a[-1])]==[sum(hits[i]>=k) for k in (3,4,5)]
                assert len(set(map(frozenset,T)))==5
                counts=np.diff([0,*low(T),int(b[4]),int(a[4]),int(a[10]),N-5,N])
                assert min(counts)>=0 and sum(counts)==N
                y=int(hits[i].max());Y.append(y);P.append(counts/N)
                rows.append([label,seed,701+i,y,*counts])
        Y=np.array(Y).reshape(4,554);P=np.array(P).reshape(4,554,7)
        E=P@np.arange(7)
        arms[label]=dict(hist=np.bincount(Y.ravel(),minlength=7).tolist(),expected_counts=P.sum((0,1)).tolist(),mean=Y.mean(),fair_mean=E.mean(),seeds=Y.mean(1).tolist())
        stats.append(np.stack([Y,E,Y-E],2).mean(0))
    d=stats[0]-stats[1];y=d[:,0];s=y.sum()
    z=np.array([paired(h,q,seed) for seed in range(548000,548064)])
    with open('replay48.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['arm','seed','round','observed_max']+['max%d'%j for j in range(7)]);w.writerows(rows)
    np.savetxt('rounds48.csv',np.c_[np.arange(701,1255),stats[0][:,0],stats[1][:,0],d,z.mean(0)],delimiter=',',header='round,model,uniform,difference,fair_difference,residual_difference,paired64_difference',comments='',fmt='%.12g')
    np.savez_compressed('paired48.npz',delta=z)
    r=dict(version='V5.48',scope='Reused 701-1254. Maximum main matches per five tickets. No future scoring. Paired seeds change sampling only.',arms=arms,columns=['observed','fair','residual'],mean=d.mean(0).tolist(),block20_95=bootstrap(d),rounds_win_tie_loss=[int((y>0).sum()),int((y==0).sum()),int((y<0).sum())],round_sd=y.std(ddof=1),halves=[y[:277].mean(),y[277:].mean()],leave_one_round_range=[(s-y.max())/553,(s-y.min())/553],paired64=dict(mean=z.mean(),interval=bootstrap(z.mean(0)[:,None])[0],seed_win_tie_loss=[int((z.sum(1)>0).sum()),int((z.sum(1)==0).sum()),int((z.sum(1)<0).sum())],by_round_win_tie_loss=[int((z.sum(0)>0).sum()),int((z.sum(0)==0).sum()),int((z.sum(0)<0).sum())]),checks='36 exhaustive toy tests, 4432 prior rows, 64 paired seeds vs original sampler, no within-bundle duplicates',sha256={f:sha(f) for f in ['max48.py','manifest47.json','replay48.csv','rounds48.csv','paired48.npz']})
    Path('result_V5_48.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
