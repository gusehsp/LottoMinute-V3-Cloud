from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys,comb
def run():
    for f,h in json.loads(Path('manifest62.json').read_text())['sha256'].items():assert sha(f)==h
    x=data()
    if '--reuse' in sys.argv:v=np.loadtxt('null.tmp',delimiter=',')
    else:
        buf=io.StringIO();np.savetxt(buf,x,fmt='%d')
        subprocess.run(['g++','-O3','-march=native','walk63.cpp','-o','walk63'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./walk63'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    A=v[:,2:].reshape(-1,4,5)
    masks=(1<<x[:,:6]).sum(1);d=np.zeros(1253)
    for t in range(10,1252):
        T=(masks[t]^(1<<x[t,:6]))|(1<<x[t,6])
        c=np.bincount(np.bitwise_count(masks[:t,None]&T).ravel(),minlength=7)
        d[t+1]=10*comb(45,6)*sum(comb(i,4)*int(c[i]) for i in range(4,7))/(6*t*15*comb(41,2))-10
    def flags(a):
        f=np.zeros((138,len(a)),bool)
        for j in range(138):
            for k in range(149+j,len(a),138):f[j,k:k+138]=a[k-138:k].mean()<0
        return f
    allflags=flags(d);rows=[];changes=0
    for i,k in enumerate(range(701,1253,138)):
        train=(flags(d[:k])*d[:k])[:,286:].mean(1)
        pick=int(train.round(12).argmax())
        if not i:fixed=pick
        s=slice(k,k+138);u=allflags[[pick,fixed],s]
        changes+=int((u[0]!=u[1]).sum())
        ref=[149+pick,*(u*d[s]).mean(1),*u.sum(1).tolist()]
        np.testing.assert_allclose(A[0,i],ref,rtol=0,atol=1e-10)
        rows.append([k,k+137,*ref,train[pick]])
    gate=A[:,:,1].mean(1);base=A[:,:,2].mean(1)
    np.testing.assert_allclose(base[0],json.loads(Path('result_V5_62.json').read_text())['selected'][1],atol=1e-12)
    z=np.c_[gate-base,gate,gate-v[:,1]]
    p=(z>=z[0]-1e-12).mean(0)
    with open('periods63.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['start','end','selected_phase','rolling_pct','fixed_pct','rolling_active','fixed_active','training_pct']);w.writerows(rows)
    np.savez_compressed('sim63.npz',results=A,contrasts=z)
    r=dict(version='V5.63',scope='Historical reuse, 701-1252. Expanding past from 286. Relative mass on six historical second-prize labels, not hits.',seeds=[670000,686383],periods=rows,changed_decisions=changes,rolling=gate[0],fixed=base[0],always=v[0,1],contrasts=['rolling-fixed','rolling-uniform','rolling-always'],delta_pp=z[0].tolist(),upper=p.tolist(),bonferroni3=np.minimum(1,p*3).tolist(),null95=np.quantile(z[1:],[.025,.975],axis=0).T.tolist(),checks='Four truncated histories and V5.62 fixed reference reproduced.',sha256={f:sha(f) for f in ['check63.py','walk63.cpp','periods63.csv','sim63.npz','manifest62.json']})
    Path('result_V5_63.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
