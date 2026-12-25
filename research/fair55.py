from second55 import *
def fast(y):
    # A subset with the bonus is in 7-r target tickets, otherwise in 6-r.
    ans=[]
    for r in (2,3,4):
        groups=np.array(list(combinations(range(7),r)))
        main=(groups[:,-1]!=6)
        keys=np.sort(y[:,groups],axis=2)@(45**np.arange(r-1,-1,-1))
        # process bonus queries before adding the same round's main subsets
        order=np.argsort(main,kind='stable')
        k=keys[:,order].ravel();updates=np.tile(main[order],len(y))
        idx=k.argsort(kind='stable');a=k[idx]
        s=np.r_[0,updates[idx].cumsum()[:-1]]
        start=np.maximum.accumulate(np.arange(len(k))*np.r_[True,a[1:]!=a[:-1]])
        prior=np.empty_like(s);prior[idx]=s-s[start]
        hits=prior.reshape(keys.shape)[700:]@(7-r-main[order].astype(int))
        ans.append(.9+.1*N*hits/(6*np.arange(700,len(y))*comb(6,r)*comb(45-r,6-r)))
    return np.c_[np.array(ans).T,np.mean(ans,axis=0)]
def run():
    a=sorted((int(r[0].replace(',','')),int(r[7])-1) for r in list(csv.reader(open('history_1254.csv',encoding='utf-8-sig')))[1:] if r)
    x=np.c_[load(),[v for _,v in a]];obs=fast(x)
    np.testing.assert_allclose(obs,np.loadtxt('rounds55.csv',delimiter=',',skiprows=1)[:,1:5],atol=1e-13,rtol=0)
    for i in [701,836,1000,1240]:
        y=x.copy();y[i:]=(y[i:]+13)%45
        np.testing.assert_array_equal(fast(y)[:i-700],obs[:i-700])
    null=[]
    for seed in range(555000,556024):
        y=np.random.default_rng(seed).random((1254,45)).argsort(1)[:,:7]
        null.append(fast(y).mean(0)-1)
    null=np.array(null);d=obs.mean(0)-1
    p=(1+(null>=d).sum(0))/1025
    np.savetxt('fullnull55.csv',null,delimiter=',',header=','.join(names),comments='')
    r=dict(arms=names,scope='Full fair histories including main sets and bonuses, all models rebuilt sequentially. One-sided advantage test.',n=len(null),upper=p.tolist(),bonferroni4=np.minimum(1,4*p).tolist(),all8=np.minimum(1,8*p).tolist(),provisional4287plus4=np.minimum(1,4291*p).tolist(),null95pct=np.quantile(100*null,[.025,.975],axis=0).T.tolist(),sha256=sha('fair55.py'))
    Path('fair_V5_55.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
