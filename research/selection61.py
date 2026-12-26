from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys,comb
def describe(a):
    best=a.max(1);avg=a.mean(1);med=np.median(a,axis=1);i=int(a[0].argmax())
    return dict(positive_tail=float(((a>0).sum(1)>=(a[0]>0).sum()).mean()),original=a[0,0],mean=avg[0],median=med[0],low=a[0].min(),high=best[0],first_best_start=i+149,positive=int(sum(a[0]>0)),unique=len(np.unique(a[0].round(10))),raw_at_best=float((a[:,i]>=best[0]).mean()),selection_p=float((best>=best[0]).mean()),median_p=float((med>=med[0]).mean()),null_best95=np.quantile(best[1:],[.025,.975]).tolist(),null_best_mean=best[1:].mean(),null_selection_increment=(best-avg)[1:].mean())
def run():
    for f,h in json.loads(Path('manifest60.json').read_text())['sha256'].items():assert sha(f)==h
    x=data()
    if '--reuse' in sys.argv:v=np.loadtxt('null.tmp',delimiter=',')
    else:
        buf=io.StringIO();np.savetxt(buf,x,fmt='%d')
        subprocess.run(['g++','-O3','-march=native','phase61.cpp','-o','phase61'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./phase61'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    A=v[:,1:].reshape(-1,138,3);del v
    masks=(1<<x[:,:6]).sum(1);d=np.zeros(1253)
    for t in range(10,1252):
        T=(masks[t]^(1<<x[t,:6]))|(1<<x[t,6])
        c=np.bincount(np.bitwise_count(masks[:t,None]&T).ravel(),minlength=7)
        d[t+1]=10*comb(45,6)*sum(comb(i,4)*int(c[i]) for i in range(4,7))/(6*t*15*comb(41,2))-10
    for i in range(138):
        start=149+i;use=np.zeros(len(d),bool)
        for k in range(start,1253,138):use[k:k+138]=d[k-138:k].mean()<0
        s=use*d
        np.testing.assert_allclose(A[0,i],[s[286:].mean(),s[start:start+966].mean(),use[286:].sum()],atol=1e-11,rtol=0)
        if i==0:np.testing.assert_allclose(s[149:].mean(),json.loads(Path('result_V5_60.json').read_text())['switch_pct'],atol=1e-11)
    np.savetxt('starts61.csv',np.c_[np.arange(149,287),A[0]],delimiter=',',header='first_decision,common_pct,seven_blocks_pct,common_active_rounds',comments='',fmt=['%d','%.14g','%.14g','%d'])
    np.savez_compressed('maxima61.npz',best=A.max(1)[:,:2],average=A.mean(1)[:,:2],median=np.median(A[:,:,:2],axis=1))
    r=dict(version='V5.61',scope='Post hoc quad relative second-prize mass, 138 overlapping starts. No actual hits. Common window 286-1252. Sensitivity: seven full blocks from each start.',seeds=[630000,646383],common=describe(A[:,:,0]),seven=describe(A[:,:,1]),checks='All starts and V5.60 checked using six target tickets per draw.',sha256={f:sha(f) for f in ['phase61.cpp','selection61.py','starts61.csv','maxima61.npz','manifest60.json']})
    Path('result_V5_61.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
