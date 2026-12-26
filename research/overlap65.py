from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys
def summary(v):
    n=len(v);f=v[:,5];u=v[v[:,4]<0]
    return dict(n=n,ties=int(sum(v[:,4]==0)),any=int(sum(f>0)),at_least17=int(sum(f>=17)),rate=float(np.mean(f>=17)),two_clusters=int(sum(v[:,6]>=2)),run15=int(sum(v[:,7]>=15)),fixed_leads=len(u),conditional17=int(sum(u[:,5]>=17)),conditional_rate=float(np.mean(u[:,5]>=17)),median=float(np.median(f)),central95=np.quantile(f,[.025,.975]).tolist())
def run():
    for f,h in json.loads(Path('manifest64.json').read_text())['sha256'].items():assert sha(f)==h
    if '--reuse' not in sys.argv:
        buf=io.StringIO();np.savetxt(buf,data(),fmt='%d')
        subprocess.run(['g++','-O3','-march=native','window65.cpp','-o','window65'],check=True)
        with open('null.tmp','w') as f,open('obs.tmp','w') as g:subprocess.run(['./window65'],input=buf.getvalue(),text=True,stdout=f,stderr=g,check=True)
    v=np.loadtxt('null.tmp',delimiter=',');np.testing.assert_array_equal(v[:,0],np.arange(-1,32768))
    np.testing.assert_allclose(v[:16385,3],np.load('sim63.npz')['contrasts'][:,0],rtol=0,atol=1e-11)
    a=np.loadtxt('windows64.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(a[:,[0,2]],np.loadtxt('obs.tmp',delimiter=','),rtol=0,atol=1e-11)
    d=np.zeros(552)
    for r in np.loadtxt('decisions64.csv',delimiter=',',skiprows=1):d[int(r[0])-701]=r[4]
    assert d.sum()<0
    wins=a[a[:,2]>0];assert len(wins)==v[0,5]==17
    groups=np.split(wins,np.flatnonzero(np.diff(wins[:,0])>=21)+1)
    core=[]
    for g in groups:
        l=int(g[-1,0]);h=int(g[0,1]);j=np.arange(l,h+1)-701
        core.append(dict(start=int(g[0,0]),end=int(g[-1,1]),windows=len(g),common=[l,h],drop_common_only=(d.sum()-d[j].sum())/(552-len(j))))
    np.savetxt('flips65.csv',wins,delimiter=',',header='start,end,remaining_delta_pp',comments='',fmt=['%d','%d','%.15g'])
    np.savez_compressed('sim65.npz',rows=v)
    r=dict(version='V5.65',scope='Post hoc, 701-1252. Remove scores, not training. 532 overlapping windows. Strict sign reversal either direction; ties excluded from flips, retained in total.',observed=v[0].tolist(),groups=core,best=wins[wins[:,2].argmax()].tolist(),previous=summary(v[1:16385]),fresh=summary(v[16385:]),pooled=summary(v[1:]),checks='532 historical windows and 16385 previous deltas reproduced',sha256={f:sha(f) for f in ['overlap65.py','window65.cpp','manifest64.json','flips65.csv','sim65.npz']})
    Path('result_V5_65.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
