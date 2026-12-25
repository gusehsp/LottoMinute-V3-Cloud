from pair49 import fill
from joint_V5_42 import bootstrap,sha
import csv,json,numpy as np
from pathlib import Path
I,J=np.triu_indices(6,1)
A,B=np.triu_indices(45,1)
F=fill(45,6)
U=1/990
def load():
    a=np.array(sorted([[int(r[0].replace(',',''))]+list(map(int,r[1:8])) for r in list(csv.reader(open('history_1254.csv',encoding='utf-8-sig')))[1:] if r]))
    assert np.array_equal(a[:,0],np.arange(1,1255))
    x=a[:,1:]-1
    assert x.min()>=0 and x.max()<45 and (np.diff(np.sort(x),axis=1)>0).all()
    return np.sort(x[:,:6],axis=1)
def earlier(keys):
    # Stable group ranks count strictly earlier occurrences; no repeats within a row.
    order=keys.ravel().argsort(kind='stable')
    a=keys.ravel()[order];start=np.r_[True,a[1:]!=a[:-1]]
    t=np.arange(len(a));out=np.empty_like(t)
    out[order]=t-np.maximum.accumulate(t*start)
    return out.reshape(keys.shape)
def prior(x):
    nc=np.bincount(x.ravel(),minlength=45)
    pc=np.bincount((45*x[:,I]+x[:,J]).ravel(),minlength=2025)[45*A+B]
    d=nc/(3*len(x))-2/45
    return np.array([np.full(990,U),U+.1*(d[A]+d[B])/43,.9*U+.1*pc/(15*len(x))])
def calc(x,check=False):
    t=np.arange(700,len(x))
    c=earlier(x)[700:].sum(1)
    z=earlier(45*x[:,I]+x[:,J])[700:].sum(1)
    # Incidence on winning numbers and mass on pairs contained in the winners.
    d=c/(3*t)-12/45
    inc=12/45+.1*d
    p2=np.stack([np.full(len(t),15*U),15*U+.1*5*d/43,.9*15*U+.1*z/(15*t)],1)
    inc=np.stack([np.full(len(t),12/45),inc,inc],1)
    mass=np.stack([1-inc+p2,inc-2*p2,p2],2)
    if check:
        nc=np.bincount(x[:700].ravel(),minlength=45)
        pc=np.bincount((45*x[:700,I]+x[:700,J]).ravel(),minlength=2025)
        deg=np.zeros((990,45));deg[np.arange(990),A]=1;deg[np.arange(990),B]=1
        for j,i in enumerate(t):
            d=nc/(3*i)-2/45
            W=np.array([np.full(990,U),U+.1*(d[A]+d[B])/43,.9*U+.1*pc[45*A+B]/(15*i)])
            assert W.min()>0 and pc.sum()==15*i and nc.sum()==6*i
            np.testing.assert_allclose(W.sum(1),1)
            np.testing.assert_allclose((W[2]-W[1])@deg,0,atol=1e-14)
            y=x[i];m=np.isin(A,y).astype(int)+np.isin(B,y)
            np.testing.assert_allclose(np.stack([W[:,m==k].sum(1) for k in range(3)],1),mass[j],atol=1e-13)
            nc[y]+=1;pc[45*y[I]+y[J]]+=1
    ticket=mass@F
    assert ticket.min()>0
    T=1-ticket.cumsum(2)[:,:,:6]**5
    return T.sum(2),T[:,:,3],T[:,:,4],np.log(ticket[:,:,6]*8145060)
def diff(m):return m[:,2,None]-m[:,[0,1]]
def run():
    for f,d in json.loads(Path('manifest49.json').read_text())['sha256'].items():assert sha(f)==d
    x=load();M,H4,H5,L=calc(x,True);D=diff(M)
    for i in (700,855,1020,1253):
        alt=x.copy();alt[i:]=np.sort((alt[i:]+11)%45)
        np.testing.assert_array_equal(prior(x[:i]),prior(alt[:i]))
        np.testing.assert_array_equal(calc(alt)[0][:i-700],M[:i-700])
    sim=[]
    for seed in range(550000,551024):
        y=np.sort(np.random.default_rng(seed).random((1254,45)).argsort(1)[:,:6],1)
        sim.append(diff(calc(y)[0]).mean(0))
    sim=np.array(sim);p=(1+(sim>=D.mean(0)).sum(0))/1025
    lower=(1+(sim<=D.mean(0)).sum(0))/1025
    two=np.minimum(1,2*np.minimum(lower,p))
    arms=['uniform','frequency','pair']
    np.savetxt('rounds50.csv',np.c_[np.arange(701,1255),M,H4,H5,L],delimiter=',',header='round,'+','.join(f'{k}_{a}' for k in ('max','ge4','ge5','log_gain') for a in arms),comments='',fmt=['%d']+['%.16g']*12)
    np.savetxt('null50.csv',sim,delimiter=',',header='pair_minus_uniform,pair_minus_frequency',comments='')
    r=dict(version='V5.50',scope='Reused 701-1254. Expanding history 1 to t-1. Five independent tickets conditional on recorded draws. Not prospective.',arms=arms,mean_max=M.mean(0).tolist(),ge4=H4.mean(0).tolist(),ge5=H5.mean(0).tolist(),mean_log_gain=L.mean(0).tolist(),contrasts=['pair-uniform','pair-frequency'],mean_delta=D.mean(0).tolist(),block20_95=bootstrap(D),halves=[a.mean(0).tolist() for a in np.split(D,2)],fair1024_p=p.tolist(),lower_tail=lower.tolist(),two_sided=two.tolist(),null95=np.quantile(sim,[.025,.975],axis=0).T.tolist(),bonferroni2=np.minimum(1,2*p).tolist(),provisional4271plus2=np.minimum(1,4273*p).tolist(),checks='554 online replays x 990 weights; equal individual marginals; 4 suffix tests',sha256={f:sha(f) for f in ['cumulative50.py','manifest49.json','history_1254.csv','rounds50.csv','null50.csv']})
    Path('result_V5_50.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
