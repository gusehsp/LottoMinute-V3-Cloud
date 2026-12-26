from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys
from itertools import combinations
def metrics(S):
    y=S[:,1:];use=S[:,:-1]<0
    gate=(use*y).mean(1);always=y.mean(1)
    return np.stack([gate,gate-always,gate-use.mean(1)*always],2)
def run():
    for f,h in json.loads(Path('manifest59.json').read_text())['sha256'].items():assert sha(f)==h
    if '--reuse' in sys.argv:v=np.loadtxt('null.tmp',delimiter=',')
    else:
        buf=io.StringIO();np.savetxt(buf,data(),fmt='%d')
        subprocess.run(['g++','-O3','-march=native','blocks60.cpp','-o','blocks60'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./blocks60'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    fresh=v[:,1:].reshape(-1,9,4);orig=np.load('block59.npy')
    np.testing.assert_allclose(orig[0],fresh[0],atol=1e-12,rtol=0)
    S=np.concatenate([orig,fresh[1:]])
    z=metrics(S);obs=z[0,2]
    def pval(x):return (1+(x[:,2]>=obs).sum(0))/(1+len(x))
    q=S[0,:,2];use=q[:-1]<0;y=q[1:];g=use*y
    assert use.sum()==3
    for j in range(8):
        alt=q.copy();alt[j+1:]*=-1
        assert (alt[j]<0)==use[j]
    fixed=np.array([y[list(u)].sum()/8 for u in combinations(range(8),3)])
    np.testing.assert_allclose(g.mean()-fixed.mean(),obs[2],atol=1e-14)
    with open('decisions60.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['start','end','previous_pct','use_quad','always_pct','switch_pct','delta_vs_always_pp'])
        for i in range(8):w.writerow([149+i*138,286+i*138,q[i],int(use[i]),y[i],g[i],g[i]-y[i]])
    np.savez_compressed('null60.npz',quad=z[1:,2])
    r=dict(version='V5.60',scope='Post hoc. Relative mass assigned to six historical second-prize tickets. 149-1252, 8 blocks. No realized hits or prospective scoring.',seeds='590000-606383 and 610000-626383',active=int(use.sum()),always_pct=y.mean(),switch_pct=g.mean(),baseline_pct=0,contrasts=['switch-uniform','switch-always','switch-random_timing_same_count'],delta_pp=obs.tolist(),upper_previous=pval(z[1:16385]).tolist(),upper_fresh=pval(z[16385:]).tolist(),upper=pval(z[1:]).tolist(),bonferroni12=np.minimum(1,pval(z[1:])*12).tolist(),null95=np.quantile(z[1:,2],[.025,.975],axis=0).T.tolist(),first_last_four=[metrics(S[:1,:5])[0,2].tolist(),metrics(S[:1,4:])[0,2].tolist()],fixed_timing_total=len(fixed),fixed_at_least=int(sum(fixed>=g.mean()-1e-14)),largest_share=g.max()/g.sum(),drop_largest_switch_pct=np.delete(g,g.argmax()).mean(),checks='Prior observed values reproduced. Every decision uses previous block. Matched-count expectation checked against all 56 schedules.',sha256={f:sha(f) for f in ['switch60.py','blocks60.cpp','manifest59.json','decisions60.csv','null60.npz']})
    Path('result_V5_60.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
