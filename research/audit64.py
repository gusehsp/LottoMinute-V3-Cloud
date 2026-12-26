from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys,comb
def run():
    for f,h in json.loads(Path('manifest63.json').read_text())['sha256'].items():assert sha(f)==h
    x=data()
    if '--reuse' in sys.argv:v=np.loadtxt('null.tmp',delimiter=',')
    else:
        buf=io.StringIO();np.savetxt(buf,x,fmt='%d')
        subprocess.run(['g++','-O3','-march=native','impact64.cpp','-o','impact64'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./impact64'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    prior=np.load('sim63.npz')
    np.testing.assert_allclose(v[:,3],prior['contrasts'][:,0],rtol=0,atol=1e-11)
    masks=(1<<x[:,:6]).sum(1);d=np.zeros(1253)
    for t in range(10,1252):
        T=(masks[t]^(1<<x[t,:6]))|(1<<x[t,6])
        c=np.bincount(np.bitwise_count(masks[:t,None]&T).ravel(),minlength=7)
        d[t+1]=10*comb(45,6)*sum(comb(i,4)*int(c[i]) for i in range(4,7))/(6*t*15*comb(41,2))-10
    rr=np.arange(701,1253)
    def flags(p):
        return np.array([int(d[a-138:a].mean()<0) for a in rr-(rr-p)%138])
    ph=prior['results'][0,:,0].astype(int)
    fixed=flags(ph[0]);rolling=flags(ph[(rr-701)//138])
    diff=rolling-fixed;z=d[rr]*diff;idx=np.flatnonzero(diff)
    assert len(idx)==v[0,2]==63
    groups=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)
    blocks=[[int(rr[g[0]]),int(rr[g[-1]]),int(diff[g[0]]),z[g].sum()/552,(z.sum()-z[g].sum())/(552-len(g))] for g in groups]
    loo=(z.sum()-z[idx])/551
    ks=[0,1,3,5,10]
    trim=[np.sort(z)[k:552-k].mean() for k in ks]
    np.testing.assert_allclose(trim,v[0,3:],atol=1e-12)
    order=idx[np.argsort(-np.abs(z[idx]))]
    absdrop=[(z.sum()-z[order[:k]].sum())/(552-k) for k in ks]
    with open('decisions64.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['round','rolling','fixed','quad_pct','rolling_minus_fixed_pp','contribution_pp','leave_one_out_pp'])
        for i in order:w.writerow([rr[i],rolling[i],fixed[i],d[rr[i]],z[i],z[i]/552,(z.sum()-z[i])/551])
    np.savez_compressed('trim64.npz',changes=v[:,2],trim=v[:,3:])
    r=dict(version='V5.64',scope='701-1252 historical replay; rolling minus fixed, pp relative second-prize mass. Score exclusions only. Same 16384 null paths as V5.63.',counts=[int(sum(diff==1)),int(sum(diff==-1))],blocks=blocks,positive=int((z>0).sum()),negative=int((z<0).sum()),leave_one_range=[loo.min(),loo.max()],k=ks,trim=trim,drop_absolute=absdrop,trim_null95=np.quantile(v[1:,3:],[.025,.975],axis=0).T.tolist(),checks='All 16385 original differences matched; 63 decisions and five trims cross-checked.',sha256={f:sha(f) for f in ['audit64.py','impact64.cpp','decisions64.csv','trim64.npz','manifest63.json']})
    Path('result_V5_64.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
