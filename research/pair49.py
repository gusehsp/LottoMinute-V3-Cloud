from exact48 import history,signals,bootstrap,sha,law
import numpy as np,json,csv
from math import comb
from itertools import combinations
from pathlib import Path
def weights(q):
    n=q.shape[1];p=.9/n+.1*q;d=q-1/n
    i,j=np.triu_indices(n,1)
    base=(p[:,i]+p[:,j])/(n-1)
    z=d[:,i]*d[:,j]+(d[:,i]**2+d[:,j]**2-(d*d).sum(1,keepdims=True)/(n-1))/(n-2)
    pair=base+.1*z
    assert pair.min()>0
    np.testing.assert_allclose(pair.sum(1),1)
    np.testing.assert_allclose(z@((i[:,None]==np.arange(n)).astype(float)+(j[:,None]==np.arange(n))),0,atol=1e-13)
    return np.stack([np.full_like(pair,1/len(i)),base,pair],1)
def fill(n,k):
    F=np.zeros((3,k+1))
    for a in range(3):
        for j in range(k-1):
            F[a,j+a]=comb(k-a,j)*comb(n-2-k+a,k-2-j)/comb(n-2,k-2)
    return F
def evaluate(h,verify=False):
    q=signals(h[:-1]);x=h[1:,:6];d=q-1/45
    r=np.take_along_axis(d,x,1);s=r.sum(1);v=(r*r).sum(1)
    # Sum of the centered interaction over the 15 pairs in the six winning numbers.
    u=.1*((s*s-v)/2+(5*v-15*(d*d).sum(1)/44)/43)
    a=6/45+.1*s
    def mass(t):
        return np.stack([(1-t)*38/44,(t*39+(1-t)*6)/44,t*5/44],1)
    B=mass(a)
    P=np.stack([mass(np.full(len(q),6/45)),B,B+u[:,None]*[1,-2,1]],1)
    ticket=P@fill(45,6)
    assert ticket.min()>0
    if verify:
        W=weights(q);i,j=np.triu_indices(45,1)
        X=np.zeros_like(q,dtype=int);np.put_along_axis(X,x,1,1)
        m=X[:,i]+X[:,j]
        for k in range(3):np.testing.assert_allclose((W*(m==k)[:,None,:]).sum(2),P[:,:,k],atol=1e-13)
        np.testing.assert_allclose(ticket[:,1]@np.arange(7),ticket[:,2]@np.arange(7),atol=1e-13,rtol=0)
    F=ticket.cumsum(2)[:,:,:6]**5
    return (1-F).sum(2),1-F[:,:,3],1-F[:,:,4]
def test():
    n=10;k=6;T=np.array(list(combinations(range(n),k)))
    q=np.arange(1,n+1)[None,:]/55
    W=weights(q)[0];i,j=np.triu_indices(n,1);B=np.zeros((len(T),n),bool)
    np.put_along_axis(B,T,True,1)
    prob=(W@(B[:,i]&B[:,j]).T)/comb(n-2,k-2)
    np.testing.assert_allclose(prob.sum(1),1)
    for b in B:
        m=b[i].astype(int)+b[j]
        counts=B[:,b].sum(1)
        direct=np.stack([prob[:,counts==z].sum(1) for z in range(7)],1)
        np.testing.assert_allclose(direct,W@fill(n,k)[m],atol=1e-13)
def run():
    for f,d in json.loads(Path('manifest48.json').read_text())['sha256'].items():assert sha(f)==d
    test();h=history();M,H4,H5=evaluate(h,True)
    old=json.loads(Path('expected_V5_48.json').read_text())
    np.testing.assert_allclose(M.mean(0)[:2],[old['uniform_mean'],old['model_mean']],atol=1e-13,rtol=0)
    for t in [1,139,278,553]:
        alt=h.copy();alt[t:]=(alt[t:]+9)%45
        np.testing.assert_array_equal(weights(signals(alt[t-1:t])),weights(signals(h[t-1:t])))
        np.testing.assert_array_equal(evaluate(alt)[0][:t-1],M[:t-1])
    def delta(m):return m[:,2,None]-m[:,[1,0]]
    D=delta(M);null=[]
    for seed in range(549000,550024):
        y=np.random.default_rng(seed).random((555,45)).argsort(1)[:,:7]
        null.append(delta(evaluate(y)[0]).mean(0))
    null=np.array(null);p=(1+(null>=D.mean(0)).sum(0))/1025
    np.savetxt('rounds49.csv',np.c_[np.arange(701,1255),M,H4,H5],delimiter=',',header='round,'+','.join(f'{k}_{a}' for k in ('max','ge4','ge5') for a in ('uniform','single','pair')),comments='',fmt=['%d']+['%.16g']*9)
    np.savetxt('null49.csv',null,delimiter=',',header='pair_minus_single,pair_minus_uniform',comments='')
    r=dict(version='V5.49',scope='701-1254 reused historical outcomes. Conditional expectation for five independently generated tickets. No prospective tickets or scores.',arms=['uniform','single','pair'],mean_max=M.mean(0).tolist(),ge4=H4.mean(0).tolist(),ge5=H5.mean(0).tolist(),contrasts=['pair-single','pair-uniform'],mean_delta=D.mean(0).tolist(),block20_95=bootstrap(D),halves=[a.mean(0).tolist() for a in np.split(D,2)],fair1024_p=p.tolist(),bonferroni2=np.minimum(1,2*p).tolist(),provisional4269plus2=np.minimum(1,4271*p).tolist(),checks='210 x 210 small outcomes/tickets, all 990 pair weights each round, zero marginal change, 4 suffix tests, V5.48 reproduced',sha256={f:sha(f) for f in ['pair49.py','manifest48.json','rounds49.csv','null49.csv']})
    Path('result_V5_49.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
