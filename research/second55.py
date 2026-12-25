from quad53 import load,sha,Path,bootstrap,comb,np,json,combinations
import csv
N=comb(45,6);U=6/N
names=['pair','triple','quad','mix']
def score(x,b):
    # Count only earlier main subsets. Query each candidate ticket before updating.
    result=np.zeros((554,39,6,3))
    labels=np.empty((554,39),int)
    for column,r in enumerate([2,3,4]):
        subsets=np.array(list(combinations(range(6),r)))
        powers=45**np.arange(r-1,-1,-1)
        codes=x[:,subsets]@powers
        c=np.zeros(45**r,np.int32)
        for t,row in enumerate(codes):
            if t>=700:
                i=t-700
                labels[i]=np.setdiff1d(np.arange(45),x[t])
                T=np.tile(x[t],(39,6,1))
                T[:,np.arange(6),np.arange(6)]=labels[i,:,None]
                T.sort(axis=2)
                S=c[T[:,:,subsets]@powers].sum(2)
                result[i,:,:,column]=.9+.1*N*S/(t*len(subsets)*comb(45-r,6-r))
            c[row]+=1
    assert (labels==b[700:,None]).sum()==554
    return np.concatenate([result,result.mean(3,keepdims=True)],3),labels
def run():
    for f,d in json.loads(Path('manifest54.json').read_text())['sha256'].items():assert sha(f)==d
    x=load()
    a=sorted((int(r[0].replace(',','')),int(r[7])-1) for r in list(csv.reader(open('history_1254.csv',encoding='utf-8-sig')))[1:] if r)
    b=np.array([j for _,j in a]);R,L=score(x,b)
    idx=np.arange(554);actual=(L==b[700:,None]).argmax(1)
    A=R[idx,actual]
    # Independently sum over past main sets for each of the 3324 observed labels.
    masks=(1<<x).sum(1)
    lookup=np.array([[comb(h,r)/comb(6,r)/comb(45-r,6-r)*N for r in [2,3,4]] for h in range(7)])
    for i in idx:
        t=i+700;T=(masks[t]^(1<<x[t]))|(1<<b[t])
        h=np.bitwise_count(masks[:t,None]&T)
        np.testing.assert_allclose(.9+.1*lookup[h].mean(0),A[i,:,:3],atol=1e-11,rtol=0)
    # Relative mass averaged over possible bonuses equals relative mass of exactly five main hits.
    import mix54
    Z=mix54.evaluate(x)
    ge5=1-(1-Z[:,:4,4])**.2;ge6=1-(1-Z[:,:4,5])**.2
    np.testing.assert_allclose((ge5-ge6)[:,1:]*N/234,R[:,:,:,:3].mean((1,2)),atol=2e-11,rtol=0)
    ratio=R.mean(2);obs=ratio[idx,actual];base=ratio.mean(1);gain=obs-base
    # Under fair draws bonuses are conditionally independent given all main sets.
    samples=[]
    for seed in range(55500,55516):
        g=np.random.default_rng(seed)
        draws=g.integers(39,size=(1024,554))
        samples.append((ratio[idx,draws]-base).mean(1))
    null=np.vstack(samples);p=(1+(null>=gain.mean(0)).sum(0))/(1+len(null))
    p2=np.minimum(1,2*np.minimum(p,(1+(null<=gain.mean(0)).sum(0))/(1+len(null))))
    prob=obs*U
    five=-np.expm1(5*np.log1p(-prob))
    np.savetxt('rounds55.csv',np.c_[idx+701,obs,base,gain],delimiter=',',header='round,'+','.join(k+'_'+a for k in ['relative_mass','bonus_average','bonus_gain'] for a in names),comments='',fmt=['%d']+['%.16g']*12)
    np.savez_compressed('scores55.npz',observed_labels=A,conditional_null=null,relative_mass=ratio,candidates=L+1)
    r=dict(version='V5.55',scope='Reused 701-1254; probability assigned by ticket generators to historical second-prize labels, no ticket hits. Bonuses only for scoring.',arms=names,uniform_ticket=U,uniform_five=1-(1-U)**5,mean_ticket=prob.mean(0).tolist(),mean_five=five.mean(0).tolist(),relative_change_pct=(100*(obs.mean(0)-1)).tolist(),round_block20_95_pct=bootstrap(100*(obs-1)),halves_pct=[(100*(v.mean(0)-1)).tolist() for v in np.split(obs,2)],bonus_only_pct=(100*gain.mean(0)).tolist(),bonus_conditional_upper=p.tolist(),bonus_two_sided=p2.tolist(),bonus_bonferroni4=np.minimum(1,4*p).tolist(),provisional4283plus4=np.minimum(1,4287*p).tolist(),checks='3324 labels against independent overlap counts; 554x39 bonus candidates vs V5.54 exact five; 16384 conditional bonus histories, fixed main sets',sha256={f:sha(f) for f in ['second55.py','manifest54.json','history_1254.csv','rounds55.csv','scores55.npz']})
    Path('result_V5_55.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
