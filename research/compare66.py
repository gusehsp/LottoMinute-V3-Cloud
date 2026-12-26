from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys
def run():
    for f,h in json.loads(Path('manifest65.json').read_text())['sha256'].items():assert sha(f)==h
    if '--reuse' in sys.argv:v=np.loadtxt('null.tmp',delimiter=',')
    else:
        buf=io.StringIO();np.savetxt(buf,data(),fmt='%d')
        subprocess.run(['g++','-O3','-march=native','joint66.cpp','-o','joint66'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./joint66'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    a=v[:,3:].reshape(-1,4,2,2)
    old=np.load('sim63.npz')['results']
    np.testing.assert_allclose(a[:,:,:,0],old[:,:,[2,1]],atol=1e-11,rtol=0)
    def read(n):return np.loadtxt('rounds%d.csv'%n,delimiter=',',skiprows=1)[:552]
    m=read(54);s=read(55)
    for z in [m,s]:np.testing.assert_array_equal(z[:,0],np.arange(701,1253))
    u=m[0,1]
    score=np.r_[0,100*(s[:,1:5].mean(0)-1),a[0,:,:,0].mean(0)]
    mx=np.r_[m[:,1:6].mean(0),u+a[0,:,:,1].mean(0)]
    np.testing.assert_allclose(v[0,1:3],[score[3],mx[3]-u],atol=1e-12,rtol=0)
    mx[0]=u
    names=['uniform','pair','triple','quad','mix','fixed','rolling']
    ranks=np.stack([(-w).argsort().argsort()+1 for w in [score,mx]],1)
    with open('rank66.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['strategy','second_relative_pct','max_expected','diff_max','rank_second','rank_max'])
        for i,n in enumerate(names):w.writerow([n,score[i],mx[i],mx[i]-u,*ranks[i]])
    z=np.concatenate([v[:,None,1:3],a.mean(1)],axis=1)
    p=(z>=z[0]-1e-12).mean(0)
    both=(z[:,:,0]>0)&(z[:,:,1]>0)
    # Intersection-union test: evidence required on both endpoints.
    q=np.maximum(p[:,0],p[:,1])
    np.savez_compressed('sim66.npz',scores=z,blocks=a[0])
    r=dict(version='V5.66',scope='Historical 701-1252. Descriptive ranks for seven strategies. Three quad policies calibrated via 16384 fair histories reused from V5.63.',policies=['quad','fixed','rolling'],endpoints=['second_relative_pct','max_minus_uniform'],observed=z[0].tolist(),upper=p.tolist(),both_p=q.tolist(),both_adjusted3=np.minimum(1,q*3).tolist(),null95=np.quantile(z[1:],[.025,.975],axis=0).tolist(),both_positive_rate=both[1:].mean(0).tolist(),any_positive_rate=both[1:].any(1).mean(),fixed_by_period=a[0,:,0].tolist(),rank_correlation=np.corrcoef(ranks.T)[0,1],checks='All 4x2 period second scores x 16385 histories reproduced. Always quad vs V5.54 and V5.55.',sha256={f:sha(f) for f in ['compare66.py','joint66.cpp','rank66.csv','sim66.npz','manifest65.json']})
    Path('result_V5_66.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
