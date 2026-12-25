from cumulative50 import load,earlier,I,J,sha,bootstrap,Path,np,json,calc,diff
from itertools import combinations
from math import comb
C=np.array(list(combinations(range(6),3)))
ALL=np.array(list(combinations(range(45),3)))
def key(t):return t[...,0]*2025+t[...,1]*45+t[...,2]
F=np.zeros((4,7))
for a in range(4):
    for j in range(4):F[a,a+j]=comb(6-a,j)*comb(36+a,3-j)/comb(42,3)
U=np.array([comb(6,k)*comb(39,3-k)/14190 for k in range(4)])
def predict(x,check=False):
    t=np.arange(700,len(x));K=key(x[:,C])
    # First three binomial moments of hits among the three selected balls.
    m1=earlier(x)[700:].sum(1)/(2*t)
    m2=earlier(45*x[:,I]+x[:,J])[700:].sum(1)/(5*t)
    m3=earlier(K)[700:].sum(1)/(20*t)
    mass=.9*U+.1*np.stack([1-m1+m2-m3,m1-2*m2+3*m3,m2-3*m3,m3],1)
    if check:
        idx=key(ALL);c=np.zeros(45**3,int);seen=[];unseen=[]
        for i,row in enumerate(K):
            if i>=700:
                w=.9/14190+.1*c[idx]/(20*i)
                assert w.min()>0 and c.sum()==20*i
                match=np.zeros(45,int);match[x[i]]=1
                ref=np.bincount(match[ALL].sum(1),weights=w,minlength=4)
                np.testing.assert_allclose(ref,mass[i-700],rtol=0,atol=2e-13)
                seen.append(int(np.count_nonzero(c[idx])))
                unseen.append(int((c[row]==0).sum()))
            c[row]+=1
        return dict(known_first=seen[0],known_last=seen[-1],known_after=int(np.count_nonzero(c)),scored_unseen=sum(unseen),scored_total=len(t)*20)
    ticket=mass@F
    assert ticket.min()>0
    T=1-ticket.cumsum(1)[:,:6]**5
    return np.c_[T.sum(1),T[:,3],T[:,4],np.log(ticket[:,6]*comb(45,6))]
def run():
    for f,d in json.loads(Path('manifest51.json').read_text())['sha256'].items():assert sha(f)==d
    x=load();audit=predict(x,True);Z=predict(x)
    for i in [700,810,975,1253]:
        y=x.copy();y[i:]=np.sort((y[i:]+13)%45)
        np.testing.assert_array_equal(predict(y)[:i-700],Z[:i-700])
    old=np.loadtxt('rounds50.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(calc(x)[0],old[:,1:4],rtol=0,atol=1e-14)
    base=old[:,[1,3]];D=Z[:,0,None]-base
    prior=np.loadtxt('null50.csv',delimiter=',',skiprows=1)
    sim=[]
    for j,seed in enumerate(range(550000,551024)):
        y=np.sort(np.random.default_rng(seed).random((1254,45)).argsort(1)[:,:6],1)
        B=calc(y)[0];np.testing.assert_allclose(diff(B).mean(0),prior[j],atol=1e-14,rtol=0)
        sim.append((predict(y)[:,0,None]-B[:,[0,2]]).mean(0))
    sim=np.array(sim);p=(1+(sim>=D.mean(0)).sum(0))/1025
    two=np.minimum(1,2*np.minimum(p,(1+(sim<=D.mean(0)).sum(0))/1025))
    np.savetxt('rounds52.csv',np.c_[old[:,0],base,Z],delimiter=',',header='round,uniform,pair,triple,ge4_triple,ge5_triple,log_gain_triple',comments='',fmt=['%d']+['%.16g']*6)
    np.savetxt('null52.csv',sim,delimiter=',',header='triple_minus_uniform,triple_minus_pair',comments='')
    r=dict(version='V5.52',scope='701-1254 historical only, 90% uniform + 10% past triple frequencies. Expected maximum for five independent tickets.',coverage=audit,arms=['uniform','pair','triple'],mean_max=np.c_[base,Z[:,0]].mean(0).tolist(),ge4=np.c_[old[:,[4,6]],Z[:,1]].mean(0).tolist(),ge5=np.c_[old[:,[7,9]],Z[:,2]].mean(0).tolist(),mean_log_gain=np.c_[old[:,[10,12]],Z[:,3]].mean(0).tolist(),contrasts=['triple-uniform','triple-pair'],delta=D.mean(0).tolist(),block20_95=bootstrap(D),halves=[a.mean(0).tolist() for a in np.split(D,2)],fair1024_p=p.tolist(),two_sided=two.tolist(),null95=np.quantile(sim,[.025,.975],axis=0).T.tolist(),bonferroni2=np.minimum(1,2*p).tolist(),provisional4275plus2=np.minimum(1,4277*p).tolist(),checks='554 online full enumerations of 14190 triples, four suffix tests, 1024 paired null histories',sha256={f:sha(f) for f in ['triple52.py','manifest51.json','history_1254.csv','rounds52.csv','null52.csv']})
    Path('result_V5_52.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
