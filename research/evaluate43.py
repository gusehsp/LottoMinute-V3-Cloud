from predict43 import *
h=history()
v=np.loadtxt('bonus43.csv',delimiter=',',skiprows=1)
np.testing.assert_array_equal(v[:,0],np.arange(701,1255))
p=v[:,1:]
g=np.random.default_rng(54300)
for n in (7,9,12,15):
    X=np.array(list(combinations(range(n),6)))
    Q=g.dirichlet(np.ones(n),size=8)
    for q,res in zip(Q,marginal(Q)):
        m=.9+.1*n/6*q[X].sum(1)
        ref=(m[:,None]*conditional(np.tile(q,(len(X),1)),X)).mean(0)
        np.testing.assert_allclose(ref,res,rtol=0,atol=1e-12)
np.testing.assert_allclose(marginal(np.ones((1,45))/45),1/45,atol=1e-12,rtol=0)
for i in (0,137,277,553):
    alt=h.copy();alt[i+1:]=(alt[i+1:]+11)%45
    np.testing.assert_array_equal(signals(alt[:-1])[:i+1],signals(h[:i+1]))
    np.testing.assert_allclose(marginal(signals(alt[i:i+1]))[0],p[i],atol=1e-14,rtol=0)
b=h[1:,6];k=np.arange(len(b));obs=p[k,b]
z=np.c_[np.log(45*obs),2*obs-(p*p).sum(1)-1/45]
# Within one parity, transition pairs are disjoint. Across parities apply Bonferroni.
parts=[]
for a in (0,1):
    l=np.log(45*p[a::2]);idx=np.arange(len(l));s=z[a::2,0].mean()
    hits=[]
    for seed in range(54301,54309):
        rng=np.random.default_rng(seed+10*a)
        hits.append(int((l[idx,rng.integers(45,size=(4096,len(l)))].mean(1)>=s).sum()))
    parts.append(dict(first=701+a,n=len(l),mean=s,upper_p=(1+sum(hits))/32769,hits=hits))
pv=min(1.,2*min(r['upper_p'] for r in parts))
r=dict(version='V5.43',scope='701-1254 reused exploratory only. Previous draw only. No tickets or prospective scores.',files={f:sha(f) for f in ['history_1254.csv','joint_V5_42.py','predict43.py','marginal43.cpp','evaluate43.py','bonus43.csv']},n=len(p),subsets=len(p)*comb(45,6),max_norm_error=float(abs(p.sum(1)-1).max()),columns=['bonus log gain vs uniform 45','Brier sum gain'],mean=z.mean(0).tolist(),block20_95=bootstrap(z),conditional42=score(h)[:,1].mean(),parity=parts,bonferroni2=pv,provisional4264plus2=min(1.,pv*2133),checks='32 direct small cases, uniform 45, 4 future mutations; 8 seeds x 4096 null paths per parity',decision='Keep uniform baseline. No new future data.')
np.savetxt('gains43.csv',np.c_[k+701,z],delimiter=',',header='round,log_gain,brier_gain',comments='',fmt=['%d','%.15g','%.15g'])
Path('result_V5_43.json').write_text(json.dumps(r,indent=2)+'\n')
print(r)
