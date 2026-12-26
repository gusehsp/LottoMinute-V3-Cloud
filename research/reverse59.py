from fair55 import load,Path,sha,np,json,csv,comb
import subprocess,io,sys
def simulate(x):
    buf=io.StringIO();np.savetxt(buf,x,fmt='%d')
    subprocess.run(['g++','-O3','-march=native','blocks59.cpp','-o','blocks59'],check=True)
    v=np.loadtxt(io.StringIO(subprocess.check_output(['./blocks59'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    np.save('block59.npy',v[:,1:].reshape(-1,9,4))
def data():
    a=sorted((int(r[0].replace(',','')),int(r[7])-1) for r in list(csv.reader(open('history_1254.csv',encoding='utf-8-sig')))[1:] if r)
    return np.c_[load(),[v for _,v in a]]
if __name__=='__main__' and '--reuse' not in sys.argv:simulate(data())
def run():
    for f,h in json.loads(Path('manifest58.json').read_text())['sha256'].items():assert sha(f)==h
    x=data();S=np.load('block59.npy')
    masks=(1<<x[:,:6]).sum(1)
    ref=[]
    for t in range(10,1252):
        T=(masks[t]^(1<<x[t,:6]))|(1<<x[t,6])
        h=np.bitwise_count(masks[:t,None]&T)
        counts=np.bincount(h.ravel(),minlength=7)
        z=[10*comb(45,6)*sum(comb(i,r)*int(c) for i,c in enumerate(counts))/(6*t*comb(6,r)*comb(45-r,6-r))-10 for r in (2,3,4)]
        ref.append(z+[np.mean(z)])
    np.testing.assert_allclose(S[0],np.array(ref).reshape(9,138,4).mean(1),rtol=0,atol=1e-11)
    prev=np.loadtxt('rounds55.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(ref[690:],100*(prev[:552,1:5]-1),rtol=0,atol=1e-10)
    rev=S[:,1:]*S[:,:-1]<0
    def report(a):
        c=a.sum(1)
        return dict(n=a.shape[1],hits=c[0].tolist(),fair_mean=c[1:].mean(0).tolist(),upper=(c>=c[0]).mean(0).tolist(),any_of_four=float((c.max(1)>=c[0,2]).mean()))
    q=rev[:,:,2];alt=q[:,5:].all(1)
    names=['pair','triple','quad','mix']
    with open('blocks59.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['start','end',*names,'quad_pred_sign','quad_actual_sign','quad_correct'])
        for i,row in enumerate(S[0]):w.writerow([11+138*i,148+138*i,*row,-np.sign(S[0,i-1,2]) if i else '',np.sign(row[2]),int(q[0,i-1]) if i else ''])
    r=dict(version='V5.59',scope='Historical post hoc, 11-700 earlier replay, 701-1252 discovery replay. 1-10 warmup, 1253-54 incomplete. Predict sign of relative mass only.',arms=names,quad_pct=S[0,:,2].tolist(),earlier=report(rev[:,:4]),discovery=report(rev[:,5:]),all_with_bridge=report(rev),bridge=bool(q[0,4]),conditional_n=int(alt[1:].sum()),conditional_earlier_upper=float((q[alt][:,:4].sum(1)>=q[0,:4].sum()).mean()),seeds=[590000,606383],checks='1242 direct round reconstructions, 552 past scores vs V5.55',sha256={f:sha(f) for f in ['blocks59.cpp','reverse59.py','manifest58.json','blocks59.csv','block59.npy']})
    Path('result_V5_59.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
