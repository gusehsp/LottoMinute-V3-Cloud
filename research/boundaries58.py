from fair55 import load,Path,sha,np,json,csv
from itertools import product
import subprocess,io,sys
def simulate():
    a=sorted((int(r[0].replace(',','')),int(r[7])-1) for r in list(csv.reader(open('history_1254.csv',encoding='utf-8-sig')))[1:] if r)
    buf=io.StringIO();np.savetxt(buf,np.c_[load(),[j for _,j in a]],fmt='%d')
    subprocess.run(['g++','-O3','-march=native','sim58.cpp','-o','sim58'],check=True)
    v=np.loadtxt(io.StringIO(subprocess.check_output(['./sim58'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    np.save('prefix.tmp.npy',v[:,1:].reshape(-1,16,4))
if __name__=='__main__' and '--reuse' not in sys.argv:simulate()
def rank(v):
    return len(v)-np.searchsorted(np.sort(v),v,side='left')
def run():
    for f,h in json.loads(Path('manifest57.json').read_text())['sha256'].items():assert sha(f)==h
    x=np.load('prefix.tmp.npy');n=len(x)
    old=np.load('ranges57.npz')['ranges']
    d=100*(np.loadtxt('rounds55.csv',delimiter=',',skiprows=1)[:,1:5]-1)
    shifts=list(product(range(-20,21,10),repeat=3))
    names=['pair','triple','quad','mix'];v=np.empty((n,125,4));raw=np.empty((125,4));means=[]
    alternating=np.ones((n,4),bool)
    low=np.full(n,n)
    for j,s in enumerate(shifts):
        cuts=np.array([139,278,416])+s
        ix=np.array([2,7,12])+np.array(s)//10
        y=np.diff(x[:,[*ix,15]],axis=1,prepend=0)/np.diff([0,*cuts,554])[None,:,None]
        alternating&=(y[:,1:]*y[:,:-1]<0).all(1)
        ref=np.array([u.mean(0) for u in np.split(d,cuts)])
        np.testing.assert_allclose(y[0],ref,atol=1e-11,rtol=0);means.append(ref)
        v[:,j]=np.ptp(y,axis=1)
        for k in range(4):
            r=rank(v[:,j,k]);raw[j,k]=r[0];low=np.minimum(low,r)
    np.testing.assert_allclose(v[:,62],old[:,8:12],atol=1e-11,rtol=0)
    def adjust(z):return np.searchsorted(np.sort(z),raw,side='right')/n
    adj=adjust(low)
    for i in list(range(8))+list(range(12,20)):low=np.minimum(low,rank(old[:,i]))
    full=adjust(low)
    med=np.median(v,axis=1);ranks=np.stack([rank(a) for a in med.T],1)
    mp=(ranks.min(1)[:,None]<=ranks[0]).mean(0)
    with open('comparisons58.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','shift1','shift2','shift3','mean1','mean2','mean3','mean4','range_pp','raw_p','adj500','adj516'])
        for j,s in enumerate(shifts):
            for k,name in enumerate(names):w.writerow([name,*s,*means[j][:,k],v[0,j,k],raw[j,k]/n,adj[j,k],full[j,k]])
    np.savez_compressed('prefix58.npz',prefix=x)
    j,k=np.unravel_index(np.argmin(raw),raw.shape)
    out=dict(alternating_both_directions=alternating[1:].sum(0).tolist(),any_model=int(alternating[1:].any(1).sum()),version='V5.58',scope='Post hoc 701-1254, same 16384 fair histories as V5.57; shifts in rounds. No forecasts.',names=names,original_quad=[v[0,62,2],raw[62,2]/n,adj[62,2],full[62,2]],best=[names[k],shifts[j],v[0,j,k],raw[j,k]/n,adj[j,k],full[j,k]],quad_diagonal=[[i,v[0,shifts.index((i,i,i)),2]] for i in range(-20,21,10)],quad_min_max=[v[0,:,2].min(),v[0,:,2].max()],median_pp=med[0].tolist(),median_p4=mp.tolist(),quad_pattern=int(((np.array(means)[:,:,2]>0)==[True,False,True,False]).all(1).sum()),quad_raw_under_05=int((raw[:,2]/n<.05).sum()),checks='500 observed contrasts and all 65540 original boundary results reproduced',sha256={f:sha(f) for f in ['sim58.cpp','boundaries58.py','comparisons58.csv','prefix58.npz','manifest57.json']})
    Path('result_V5_58.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':run()
