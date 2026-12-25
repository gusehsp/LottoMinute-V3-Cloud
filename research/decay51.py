from cumulative50 import calc,diff
from cumulative50 import load,I,J,A,B,F,U,sha,bootstrap,Path,np,json
R=2**(-1/52)
def totals(keys):
    # Group equal keys in time order. Recursive doubling for exclusive prefix sums.
    idx=keys.ravel().argsort(kind='stable')
    k=keys.ravel()[idx];t=idx//keys.shape[1]
    inv=R**(-t)
    v=inv.copy();step=1
    while step<len(k):
        active=k[step:]==k[:-step]
        if not active.any():break
        v[step:]+=active*v[:-step]
        step*=2
    result=np.empty_like(v)
    result[idx]=(v/inv-1)/R
    return result.reshape(keys.shape)[700:].sum(1)
def predict(x,check=False):
    t=np.arange(700,len(x));den=(1-R**t)/(1-R)
    keys=45*x[:,I]+x[:,J]
    c=totals(x)/den;z=totals(keys)/den
    inc=12/45+.1*(c/3-12/45)
    pair=.9*15*U+.1*z/15
    freq=15*U+.1*5*(c/3-12/45)/43
    p2=np.stack([pair,freq],1)
    mass=np.stack([1-inc[:,None]+p2,inc[:,None]-2*p2,p2],2)
    if check:
        h=np.zeros(2025)
        for i,row in enumerate(keys):
            if i>=700:
                w=.9*U+.1*h[45*A+B]/h.sum()
                assert min(w)>0
                np.testing.assert_allclose(w.sum(),1,atol=1e-13,rtol=0)
                m=np.isin(A,x[i]).astype(int)+np.isin(B,x[i])
                np.testing.assert_allclose(np.bincount(m,weights=w,minlength=3),mass[i-700,0],atol=1e-12,rtol=0)
            h*=R;h[row]+=1
    ticket=mass@F
    assert ticket.min()>0
    T=1-ticket.cumsum(2)[:,:,:6]**5
    return T.sum(2),T[:,:,3],T[:,:,4],np.log(ticket[:,:,6]*8145060)
def run():
    for f,d in json.loads(Path('manifest50.json').read_text())['sha256'].items():assert sha(f)==d
    assert abs(R**52-.5)<1e-14
    x=load();M,H4,H5,L=predict(x,True)
    old=np.loadtxt('rounds50.csv',delimiter=',',skiprows=1)
    np.testing.assert_array_equal(old[:,0],np.arange(701,1255))
    D=M[:,0,None]-old[:,[1,3]]
    for i in (700,855,1020,1253):
        y=x.copy();y[i:]=np.sort((y[i:]+11)%45)
        np.testing.assert_allclose(predict(y)[0][:i-700],M[:i-700],atol=1e-13,rtol=0)
    # Same 1024 histories as V5.50, paired by seed.
    prior=np.loadtxt('null50.csv',delimiter=',',skiprows=1)
    null=[]
    for j,seed in enumerate(range(550000,551024)):
        y=np.sort(np.random.default_rng(seed).random((1254,45)).argsort(1)[:,:6],1)
        np.testing.assert_allclose(diff(calc(y)[0]).mean(0),prior[j],atol=1e-14,rtol=0)
        a=predict(y)[0][:,0].mean()-old[0,1]
        null.append([a,a-prior[j,0]])
    null=np.array(null)
    p=(1+(null>=D.mean(0)).sum(0))/1025
    two=np.minimum(1,2*np.minimum(p,(1+(null<=D.mean(0)).sum(0))/1025))
    np.savetxt('rounds51.csv',np.c_[old[:,0],old[:,[1,3]],M,H4,H5,L],delimiter=',',header='round,uniform,cumulative,decay,frequency,ge4_decay,ge4_frequency,ge5_decay,ge5_frequency,log_decay,log_frequency',comments='',fmt=['%d']+['%.16g']*10)
    np.savetxt('null51.csv',null,delimiter=',',header='decay_minus_uniform,decay_minus_cumulative',comments='')
    r=dict(version='V5.51',scope='701-1254 reused. Half-life 52 fixed; uniform 90%, pair history 10%. Expected maximum among five independent tickets.',arms=['uniform','cumulative','decay','decay_frequency'],mean_max=np.c_[old[:,[1,3]],M].mean(0).tolist(),ge4=np.c_[old[:,[4,6]],H4].mean(0).tolist(),ge5=np.c_[old[:,[7,9]],H5].mean(0).tolist(),contrasts=['decay-uniform','decay-cumulative'],delta=D.mean(0).tolist(),block20_95=bootstrap(D),halves=[a.mean(0).tolist() for a in np.split(D,2)],fair1024_p=p.tolist(),two_sided=two.tolist(),null95=np.quantile(null,[.025,.975],axis=0).T.tolist(),bonferroni2=np.minimum(1,2*p).tolist(),provisional4273plus2=np.minimum(1,4275*p).tolist(),checks='1024 matched null baselines; 554 time-ordered online checks with 990 pair weights; 4 suffix changes; 52-round half-life',sha256={f:sha(f) for f in ['decay51.py','manifest50.json','history_1254.csv','rounds51.csv','null51.csv']})
    Path('result_V5_51.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
