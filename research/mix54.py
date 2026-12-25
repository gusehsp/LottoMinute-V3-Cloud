from quad53 import load,earlier,ids,np,sha,Path,bootstrap,comb,json
from itertools import product
names=['uniform','pair','triple','quad','per_ticket','per_bundle']
def hg(n,k,r):
    return np.array([comb(k,j)*comb(n-k,r-j)/comb(n,r) for j in range(r+1)])
def matrix(r):
    a=np.zeros((r+1,7))
    for j in range(r+1):a[j,j:j+7-r]=hg(45-r,6-j,6-r)
    return a
def evaluate(x,check=False):
    t=np.arange(700,len(x))
    m=[np.ones(len(t))]+[earlier(ids(x,k))[700:].sum(1)/(t*comb(6,k)) for k in range(1,5)]
    P=[np.tile(hg(45,6,6),(len(t),1))]
    if check:
        masks=(1<<x).sum(1)
        hist=np.array([np.bincount(np.bitwise_count(masks[:i]&masks[i]),minlength=7)/i for i in t])
    for r in (2,3,4):
        h=np.stack([sum((-1)**(k-j)*comb(k,j)*comb(r,k)*m[k] for k in range(j,r+1)) for j in range(r+1)],1)
        if check:
            direct=hist@np.array([hg(6,k,r) for k in range(7)])
            np.testing.assert_allclose(h,direct,atol=1e-13,rtol=0)
        P.append(.9*P[0]+.1*h@matrix(r))
    p=np.stack(P,1);assert p.min()>0
    np.testing.assert_allclose(p.sum(2),1)
    f=p.cumsum(2)[:,:,:6];b=f[:,1:]
    cdf=np.concatenate([f**5,b.mean(1,keepdims=True)**5,(b**5).mean(1,keepdims=True)],1)
    if check:
        ref=sum(b[:,list(a)].prod(1) for a in product(range(3),repeat=5))/243
        np.testing.assert_allclose(cdf[:,4],ref,atol=1e-13,rtol=0)
        assert (cdf[:,4]<=cdf[:,5]+1e-14).all()
    return 1-cdf
def run():
    for f,d in json.loads(Path('manifest53.json').read_text())['sha256'].items():assert sha(f)==d
    x=load();Z=evaluate(x,True);M=Z.sum(2)
    r52=np.loadtxt('rounds52.csv',delimiter=',',skiprows=1)
    r53=np.loadtxt('rounds53.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(M[:,:4],np.c_[r52[:,1:4],r53[:,3]],atol=1e-13,rtol=0)
    for i in [701,875,1011,1253]:
        y=x.copy();y[i:]=np.sort((y[i:]+17)%45)
        np.testing.assert_array_equal(evaluate(y)[:i-700],Z[:i-700])
    D=M[:,4,None]-M[:,:4];sim=[]
    for seed in range(550000,551024):
        y=np.sort(np.random.default_rng(seed).random((1254,45)).argsort(1)[:,:6],1)
        a=evaluate(y).sum(2).mean(0);sim.append(a[4]-a[:4])
    sim=np.array(sim)
    for f,j in [('null50.csv',1),('null52.csv',2),('null53.csv',3)]:
        ref=np.loadtxt(f,delimiter=',',skiprows=1)[:,0]
        np.testing.assert_allclose(sim[:,0]-sim[:,j],ref,rtol=0,atol=1e-13)
    p=(1+(sim>=D.mean(0)).sum(0))/1025
    two=np.minimum(1,2*np.minimum(p,(1+(sim<=D.mean(0)).sum(0))/1025))
    np.savetxt('rounds54.csv',np.c_[np.arange(701,1255),M,Z[:,:,2],Z[:,:,3],Z[:,:,4]],delimiter=',',header='round,'+','.join(k+'_'+a for k in ['max','ge3','ge4','ge5'] for a in names),comments='',fmt=['%d']+['%.16g']*24)
    np.savetxt('null54.csv',sim,delimiter=',',header=','.join('mix_minus_'+a for a in names[:4]),comments='')
    r=dict(version='V5.54',scope='701-1254 reused. Equal model probabilities, 5 tickets. No prospective scoring.',arms=names,mean_max=M.mean(0).tolist(),ge3=Z[:,:,2].mean(0).tolist(),ge4=Z[:,:,3].mean(0).tolist(),ge5=Z[:,:,4].mean(0).tolist(),per_ticket_minus_bundle=(M[:,4]-M[:,5]).mean(),contrast='per_ticket minus first four arms',delta=D.mean(0).tolist(),block20_95=bootstrap(D),halves=[a.mean(0).tolist() for a in np.split(D,2)],upper_p=p.tolist(),two_sided=two.tolist(),bonferroni4=np.minimum(1,4*p).tolist(),provisional4279plus4=np.minimum(1,4283*p).tolist(),checks='554 prior-draw overlap cross-checks per model, all 243 assignments, 4 suffix changes, reproduced 3 x 1024 null contrasts',sha256={f:sha(f) for f in ['mix54.py','manifest53.json','history_1254.csv','rounds54.csv','null54.csv']})
    Path('result_V5_54.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
