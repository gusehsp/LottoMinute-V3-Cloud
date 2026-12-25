from joint_V5_42 import *
import subprocess
def marginal(q):
    n=q.shape[1]
    data=''.join(str(n)+' '+' '.join(map(str,row))+'\n' for row in q)
    raw=subprocess.check_output(['./marginal43'],input=data,text=True)
    v=np.fromstring(raw,sep=' ').reshape(len(q),n+1)
    assert (v[:,0]==comb(n,6)).all()
    p=v[:,1:]
    assert (p>0).all()
    np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=2e-12)
    return p
def history():
    f='history_1254.csv'
    assert sha(f)=='d147ca0a56c6d01b12537c554696929038c1fb6134f00a05a3fa4ca93fa53948'
    a=np.array(sorted([[int(r[0].replace(',',''))]+list(map(int,r[1:8])) for r in list(csv.reader(open(f,encoding='utf-8-sig')))[1:] if r]))
    assert np.array_equal(a[:,0],np.arange(1,1255))
    h=a[699:,1:]-1
    assert h.min()>=0 and h.max()<45 and (np.diff(np.sort(h),axis=1)>0).all()
    return h
if __name__=='__main__':
    h=history()
    p=marginal(signals(h[:-1]))
    np.savetxt('bonus43.csv',np.c_[np.arange(701,1255),p],delimiter=',',fmt=['%d']+['%.17g']*45,header='round,'+','.join(map(str,range(1,46))),comments='')
