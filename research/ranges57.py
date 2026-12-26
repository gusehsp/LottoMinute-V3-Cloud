from fair55 import load,sha,Path,np,json,csv
import subprocess,io,sys
def run():
    for f,h in json.loads(Path('manifest56.json').read_text())['sha256'].items():assert sha(f)==h
    if '--reuse' in sys.argv:v=np.loadtxt('out.tmp',delimiter=',')
    else:
        a=sorted((int(r[0].replace(',','')),int(r[7])-1) for r in list(csv.reader(open('history_1254.csv',encoding='utf-8-sig')))[1:] if r)
        buf=io.StringIO();np.savetxt(buf,np.c_[load(),[j for _,j in a]],fmt='%d')
        subprocess.run(['g++','-O3','-march=native','sim57.cpp','-o','sim57'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./sim57'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    a=v[:,1:];d=(np.loadtxt('rounds55.csv',delimiter=',',skiprows=1)[:,1:5]-1)*100
    check=np.concatenate([np.ptp([s.mean(0) for s in np.array_split(d,k)],axis=0) for k in range(2,7)])
    np.testing.assert_allclose(check,a[0],rtol=0,atol=1e-11)
    labels=[f'{m}_{k}' for k in range(2,7) for m in ['pair','triple','quad','mix']]
    def test(z):
        # Symmetric pooled ranks, including the observed history; ties conservative.
        p=np.stack([1-np.searchsorted(np.sort(col),col,side='left')/len(z) for col in z.T],1)
        adjusted=(p.min(1)[:,None]<=p[0]).mean(0)
        return p[0],adjusted
    p,adj=test(a);i=labels.index('quad_4')
    batches=[test(np.vstack([a[0],b])) for b in np.split(a[1:],2)]
    with open('comparisons57.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model_parts','range_pp','null_ge','raw_p','minP20','bonferroni20'])
        for j,name in enumerate(labels):w.writerow([name,a[0,j],sum(a[1:,j]>=a[0,j]),p[j],adj[j],min(1,20*p[j])])
    np.savez_compressed('ranges57.npz',ranges=a,labels=labels)
    r=dict(version='V5.57',scope='Post hoc variability of historical second-prize mass, not predictions. 701-1254 reused.',seeds=[557000,573383],target=labels[i],range_pp=a[0,i],ge=int(sum(a[1:,i]>=a[0,i])),p=p[i],minP20=adj[i],bonferroni20=min(1,20*p[i]),batches_raw_adjusted=[[x[i],y[i]] for x,y in batches],smallest=labels[p.argmin()],global_p=adj.min(),provisional_4291plus20=min(1,4311*p[i]),checks='All 20 observed ranges matched V5.55 within 1e-11 pp.',sha256={f:sha(f) for f in ['ranges57.py','sim57.cpp','comparisons57.csv','ranges57.npz','manifest56.json']})
    Path('result_V5_57.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
