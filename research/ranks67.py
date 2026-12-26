from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys
names=['uniform','pair','triple','quad','mix','fixed','rolling']
def count(X):
    x=X[1:];tol=np.array([1e-10,1e-12])
    top=x>=x.max(1,keepdims=True)-tol
    both=top.all(2)
    sole=both & (top.sum(1)==1).all(1)[:,None]
    meet=(x>=X[0,5]-tol).all(2)
    def n(y):return int(y.sum())
    return dict(N=len(x),any_sole=n(sole.any(1)),any_including_ties=n(both.any(1)),sole_by_strategy=sole.sum(0).tolist(),including_ties_by_strategy=both.sum(0).tolist(),any_nonuniform_sole=n(sole[:,1:].any(1)),any_sole_meeting_observed=n((sole&meet).any(1)),any_meeting_observed=n(meet.any(1)),fixed_meeting_observed=n(meet[:,5]),fixed_sole_meeting_observed=n((sole&meet)[:,5]),tie_occurs=n((top.sum(1)>1).any(1)))
def run():
    for f,h in json.loads(Path('manifest66.json').read_text())['sha256'].items():assert sha(f)==h
    if '--reuse' in sys.argv:v=np.loadtxt('null.tmp',delimiter=',')
    else:
        buf=io.StringIO();np.savetxt(buf,data(),fmt='%d')
        subprocess.run(['g++','-O3','-march=native','winner67.cpp','-o','winner67'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./winner67'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    z=np.zeros((len(v),7,2));z[:,1:5]=v[:,1:9].reshape(-1,4,2)
    a=v[:,9:].reshape(-1,4,3,2).mean(1);z[:,5:]=a[:,:2]
    np.testing.assert_allclose(z[:,[3,5,6]],np.load('sim66.npz')['scores'],atol=1e-11,rtol=0)
    np.testing.assert_allclose(z[0],np.loadtxt('rank66.csv',delimiter=',',skiprows=1,usecols=(1,3)),atol=1e-11,rtol=0)
    assert (z[0].argmax(0)==5).all()
    literal=z.copy();literal[:,5]=a[:,2]
    np.testing.assert_allclose(literal[0],z[0])
    np.savez_compressed('sim67.npz',scores=z,literal265=a[:,2])
    r=dict(version='V5.67',scope='Historical 701-1252. Reused V5.66 fair histories, ranks on relative second-prize mass and max-match gain. Counts, not p-values.',strategies=names,thresholds=z[0,5].tolist(),reselect_train_then_freeze=count(z),literal265_instead=count(literal),seeds=[670000,686383],checks='7 observed score pairs and 3 strategies in all 16384 simulations matched V5.66',sha256={f:sha(f) for f in ['winner67.cpp','ranks67.py','sim67.npz','manifest66.json']})
    Path('result_V5_67.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
