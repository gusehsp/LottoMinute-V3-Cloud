from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys,comb
def run():
    for f,h in json.loads(Path('manifest61.json').read_text())['sha256'].items():assert sha(f)==h
    x=data()
    if '--reuse' in sys.argv:v=np.loadtxt('null.tmp',delimiter=',')
    else:
        buf=io.StringIO();np.savetxt(buf,x,fmt='%d')
        subprocess.run(['g++','-O3','-march=native','split62.cpp','-o','split62'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./split62'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    A=v[:,2:].reshape(-1,138,3)
    # Tie rule: earliest start at 12 decimal places. Selection sees training scores only.
    pick=A[:,:,0].round(12).argmax(1);chosen=A[np.arange(len(A)),pick]
    i=int(pick[0]);start=149+i
    masks=(1<<x[:,:6]).sum(1);d=np.zeros(1253)
    for t in range(10,1252):
        T=(masks[t]^(1<<x[t,:6]))|(1<<x[t,6])
        c=np.bincount(np.bitwise_count(masks[:t,None]&T).ravel(),minlength=7)
        d[t+1]=10*comb(45,6)*sum(comb(j,4)*int(c[j]) for j in range(4,7))/(6*t*15*comb(41,2))-10
    def gate(r,D):
        use=np.zeros(len(D),bool)
        for k in range(r,len(D),138):use[k:k+138]=D[k-138:k].mean()<0
        return use
    old=np.loadtxt('starts61.csv',delimiter=',',skiprows=1)
    rows=[]
    for j in range(138):
        u=gate(149+j,d);s=u*d
        np.testing.assert_array_equal(u[:701],gate(149+j,d[:701]))
        np.testing.assert_allclose(A[0,j],[s[286:701].mean(),s[701:].mean(),u[701:].sum()],rtol=0,atol=1e-11)
        np.testing.assert_allclose(s[286:].mean(),old[j,1],atol=1e-11)
    use=gate(start,d)
    for k in range(start,1253,138):
        a,b=max(701,k),min(k+138,1253)
        if b>a:rows.append([k,a,b-1,d[k-138:k].mean(),int(use[k]),d[a:b].mean(),(use*d)[a:b].sum()/552])
    test=chosen[:,1];avg=A[:,:,1].mean(1)
    z=np.c_[test,test-v[:,1],test-avg]
    with open('segments62.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['decision','first','last','prior_pct','active','quad_pct','contribution_pp']);w.writerows(rows)
    np.savetxt('starts62.csv',np.c_[np.arange(149,287),A[0]],delimiter=',',header='start,train_pct,test_pct,active_test',comments='',fmt=['%d','%.14g','%.14g','%d'])
    np.savez_compressed('null62.npz',selection=pick+149,selected=chosen,contrasts=z)
    r=dict(version='V5.62',scope='Historical replay; previous use of both windows. Fixed phase, online gate. Not independent future evidence.',train=[286,700],test=[701,1252],start=start,selected=chosen[0].tolist(),segments=rows,always=v[0,1],mean_start=avg[0],rank=1+int((A[0,:,1]>test[0]).sum()),columns=['vs_uniform','vs_always','vs_mean_phase'],delta_pp=z[0].tolist(),upper=(z>=z[0]).mean(0).tolist(),bonferroni3=np.minimum(1,3*(z>=z[0]).mean(0)).tolist(),null95=np.quantile(z[1:],[.025,.975],axis=0).T.tolist(),seeds=[650000,666383],checks='138 training-only gates, 138 score splits and V5.61 recombination',sha256={f:sha(f) for f in ['validate62.py','split62.cpp','starts62.csv','segments62.csv','null62.npz','manifest61.json']})
    Path('result_V5_62.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
