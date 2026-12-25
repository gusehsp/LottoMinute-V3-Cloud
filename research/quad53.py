from triple52 import load,earlier,sha,bootstrap,Path,np,json,combinations,comb,predict
Q=comb(45,4)
G=[np.array(list(combinations(range(6),k))) for k in range(1,5)]
def ids(x,k):
    return x[:,G[k-1]]@(45**np.arange(k-1,-1,-1))
U=np.array([comb(6,j)*comb(39,4-j)/Q for j in range(5)])
F=np.zeros((5,7))
for j in range(5):
    for a in range(3):F[j,j+a]=comb(6-j,a)*comb(35+j,2-a)/comb(41,2)
def quad(x,check=False):
    t=np.arange(700,len(x))
    # Invert binomial moments of the number of matching anchors.
    p=np.zeros((len(t),5));p[:,0]=1
    for k in range(1,5):
        counts=earlier(ids(x,k))
        m=counts[700:].sum(1)*comb(4,k)/(comb(6,k)*t)
        for j in range(k+1):p[:,j]+=(-1)**(k-j)*comb(k,j)*m
    known=np.cumsum((counts==0).sum(1))
    first=(counts[700:]==0).sum(1)
    mass=.9*U+.1*p
    if check:
        all4=np.array(list(combinations(range(45),4)))
        keys=all4@np.array([45**3,45**2,45,1])
        indices=np.searchsorted(keys,ids(x,4));c=np.zeros(Q,int)
        for i,row in enumerate(indices):
            if i>=700:
                assert c.sum()==15*i and np.count_nonzero(c)==known[i-1]
                assert (c[row]==0).sum()==first[i-700]
                mask=np.zeros(45,np.int8);mask[x[i]]=1
                hits=mask[all4].sum(1)
                ref=np.bincount(hits,weights=.9/Q+.1*c/(15*i),minlength=5)
                np.testing.assert_allclose(ref,mass[i-700],atol=5e-12,rtol=0)
            c[row]+=1
    ticket=mass@F
    assert ticket.min()>0
    tail=1-ticket.cumsum(1)[:,:6]**5
    return np.c_[tail.sum(1),tail[:,3],tail[:,4],np.log(ticket[:,6]*comb(45,6)),known[699:-1],first]
def run():
    for f,d in json.loads(Path('manifest52.json').read_text())['sha256'].items():assert sha(f)==d
    x=load();Z=quad(x,True)
    for i in (701,830,1090,1253):
        y=x.copy();y[i:]=np.sort((y[i:]+13)%45)
        np.testing.assert_array_equal(quad(y)[:i-700],Z[:i-700])
    old=np.loadtxt('rounds52.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(old[:,3:],predict(x),rtol=0,atol=1e-13)
    D=Z[:,0,None]-old[:,[1,3]]
    prior=np.loadtxt('null52.csv',delimiter=',',skiprows=1)
    sim=[]
    for j,seed in enumerate(range(550000,551024)):
        y=np.sort(np.random.default_rng(seed).random((1254,45)).argsort(1)[:,:6],1)
        a=quad(y);delta=a[:,0].mean()-old[0,1]
        if j%64==0:np.testing.assert_allclose(predict(y)[:,0].mean()-old[0,1],prior[j,0],atol=1e-13,rtol=0)
        sim.append([delta,delta-prior[j,0],a[:,5].sum()])
    sim=np.array(sim);p=(1+(sim[:,:2]>=D.mean(0)).sum(0))/1025
    two=np.minimum(1,2*np.minimum(p,(1+(sim[:,:2]<=D.mean(0)).sum(0))/1025))
    np.savetxt('rounds53.csv',np.c_[old[:,[0,1,3]],Z],delimiter=',',header='round,uniform,triple,quad,ge4_quad,ge5_quad,log_quad,known_before,first_seen',comments='',fmt=['%d']+['%.16g']*6+['%d']*2)
    np.savetxt('null53.csv',sim,delimiter=',',header='quad_minus_uniform,quad_minus_triple,first_seen',comments='')
    q=1-15/Q
    coverage=dict(possible=Q,known_first=int(Z[0,4]),known_last=int(Z[-1,4]),known_after=int(Z[-1,4:].sum()),total=len(Z)*15,first=int(Z[:,5].sum()),expected=Q*(q**700-q**1254),null95=np.quantile(sim[:,2],[.025,.975]).tolist())
    r=dict(version='V5.53',scope='701-1254 reused. 90% uniform plus 10% historical quadruples. Five independent tickets, conditional expectations only.',coverage=coverage,arms=['uniform','triple','quad'],mean_max=np.c_[old[:,[1,3]],Z[:,0]].mean(0).tolist(),ge4=[float(1-(1-11350/8145060)**5),old[:,4].mean(),Z[:,1].mean()],ge5=[float(1-(1-235/8145060)**5),old[:,5].mean(),Z[:,2].mean()],contrasts=['quad-uniform','quad-triple'],delta=D.mean(0).tolist(),block20_95=bootstrap(D),halves=[a.mean(0).tolist() for a in np.split(D,2)],upper_p=p.tolist(),two_sided=two.tolist(),bonferroni2=np.minimum(1,2*p).tolist(),provisional4277plus2=np.minimum(1,4279*p).tolist(),checks='554 chronological full enumerations of 148995 quadruples; four suffix tests; 1024 matched simulations with 16 baseline spot checks',sha256={f:sha(f) for f in ['quad53.py','manifest52.json','history_1254.csv','rounds53.csv','null53.csv']})
    Path('result_V5_53.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
