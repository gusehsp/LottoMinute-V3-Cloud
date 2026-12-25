"""Pre-draw model. T is a queried six-number ticket, never a model input."""
from predict43 import history
from joint_V5_42 import *
def tier(q,T):
    # Return relative likelihood of five mains plus bonus, and exactly five mains.
    n=q.shape[1];r=n-6
    x=np.take_along_axis(q,T,1)
    outside=np.ones_like(q,dtype=bool)
    np.put_along_axis(outside,T,False,axis=1)
    y=q[outside].reshape(len(q),r)
    a=x.sum(1,keepdims=True)-x
    # Each possible missed ticket number i is the bonus. Each outsider j fills the main set.
    s=a[:,:,None]+y[:,None,:]
    m=.9+(.1*n/6)*s
    main=m.mean((1,2))
    joint=(m*(.9+.1*r*x[:,:,None]/(1-s))).mean((1,2))
    return np.stack([joint,main],1)
def evaluate(h,details=False):
    q=signals(h[:-1])
    # Use all six winning ticket labels as scoring targets. Mean log score per round.
    out=[]
    for i in range(6):
        T=h[1:,:6].copy();T[:,i]=h[1:,6]
        out.append(tier(q,T))
    v=np.stack(out,axis=1)
    z=np.log(v).mean(1)
    metrics=np.c_[z,z[:,0]-z[:,1]]
    return (metrics,v) if details else metrics
def check():
    g=np.random.default_rng(54400)
    for n in [7,9,11]:
        T=np.array(list(combinations(range(n),6)))
        for q in [np.ones(n)/n,g.dirichlet(np.ones(n))]:
            Q=np.tile(q,(len(T),1))
            p=conditional(Q,T)
            m=(.9+.1*n/6*q[T].sum(1))/len(T)
            ref=[]
            for t in T:
                hit=np.isin(T,t).sum(1)==5
                ref.append([(m[hit]*p[hit][:,t].sum(1)).sum(),m[hit].sum()])
            pred=tier(Q,T)*np.array([6,6*(n-6)])/len(T)
            np.testing.assert_allclose(pred,ref,atol=1e-13,rtol=0)
            np.testing.assert_allclose(pred.sum(0),[6,6*(n-6)])
def run():
    check()
    h=history();z,v=evaluate(h,True)
    for i in [0,130,300,553]:
        alt=h.copy();alt[i+1:]=(alt[i+1:]+13)%45
        t=np.tile(np.arange(6),(i+1,1))
        np.testing.assert_array_equal(tier(signals(alt[:i+1]),t),tier(signals(h[:i+1]),t))
    np.testing.assert_allclose(tier(np.ones((1,45))/45,np.arange(6)[None,:]),1)
    sim=[]
    for seed in range(54401,54401+1024):
        y=np.random.default_rng(seed).random((555,45)).argsort(1)[:,:7]
        sim.append(evaluate(y).mean(0))
    sim=np.array(sim)
    p=(1+(sim>=z.mean(0)).sum(0))/(1+len(sim))
    cols=['second_vs_uniform','five_only_model_on_second_labels','increment_from_bonus']
    np.savetxt('rounds44.csv',np.c_[np.arange(701,1255),z],delimiter=',',header='round,'+','.join(cols),comments='',fmt=['%d']+['%.16g']*3)
    np.savez_compressed('scores44.npz',fair=sim,relative_likelihoods=v)
    r=dict(version='V5.44',scope='Historical reused rounds 701-1254 only; no ticket generation, prospective scoring or purchases. Scores are not hits.',files={f:sha(f) for f in ['tier44.py','joint_V5_42.py','predict43.py','history_1254.csv']},rounds=len(z),labels=len(z)*6,uniform_second=6/comb(45,6),conditional_given_five=1/39,columns=cols,mean_log_gain=z.mean(0).tolist(),block20_95=bootstrap(z),fair1024_mean=sim.mean(0).tolist(),upper_p=p.tolist(),bonferroni3=np.minimum(1,3*p).tolist(),provisional4266plus3=np.minimum(1,4269*p).tolist(),checks='Full enumeration N=7,9,11 for uniform and asymmetric inputs; uniform 45; four suffix mutations. Within-round labels averaged.',decision='Retain uniform baseline unless evidence established independently.')
    Path('result_V5_44.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
