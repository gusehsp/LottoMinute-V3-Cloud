from validate68 import np,Path,sha,json,ranks,select,names,TOL
from online69 import compare
for f,h in json.loads(Path('manifest70.json').read_text())['sha256'].items():assert sha(f)==h,f
a=np.load('sim69.npz');z=a['scores']
assert z.shape==(32769,4,7,2)
r=np.stack([ranks(z[:,k]) for k in range(4)],1)
def pick(p):
    return np.stack([select(p,'balanced'),select(-p,'balanced')],1)
c=np.stack([pick(r[:,j]) for j in range(3)],1)
np.testing.assert_array_equal(c[:,:,0],a['chosen'])
for j in range(3):
    prefix=z[:,:j+1].copy()
    np.testing.assert_array_equal(pick(ranks(prefix[:,-1])),c[:,j])
v=z[np.arange(len(z))[:,None,None],np.arange(1,4)[None,:,None],c]
np.testing.assert_allclose(v[:,:,0],a['selected'])
m=v.mean(1)
# Spearman on balanced midranks for each pair of consecutive blocks
q=r.sum(3)
b=(q[:,:,None,:]<q[:,:,:,None]).sum(3)+.5*(q[:,:,None,:]==q[:,:,:,None]).sum(3)-3.5
den=np.linalg.norm(b,axis=2)
valid=(den[:,:-1]*den[:,1:])>0
rho=np.divide((b[:,:-1]*b[:,1:]).sum(2),den[:,:-1]*den[:,1:],out=np.zeros_like(den[:,1:]),where=valid)
ok=valid.all(1);assert ok[0]
obs=rho[0].mean();null=rho[1:][ok[1:]].mean(1)
res=dict(version='V5.71',scope='Exploratory, reused V5.69 histories, no prospective draws or additional simulations',evaluation=[839,1252],seeds=[670000,702767],N=32768,rule='Prior 138 draws only. Best minimizes and worst maximizes sum of ranks then second-prize rank. Final ties use strategy order.',order=names,choices_best_worst=[[names[i] for i in row] for row in c[0]],metrics=['second mass relative percent vs uniform','expected max hits difference per five tickets'],blocks_best_worst=v[0].tolist(),mean_best_worst=m[0].tolist(),spearman=dict(observed=rho[0].tolist(),mean=obs,valid_null=len(null),undefined_excluded=32768-len(null),lower_p=(1+int((null<=obs+1e-12).sum()))/(1+len(null))))
for key,d in [('best',m[:,0]),('worst',m[:,1]),('worst_minus_best',m[:,1]-m[:,0])]:
    res[key]=compare(d[1:],d[0])
# Give the null experiment the same opportunity to choose either direction.
res['post_selection_upper_p_for_worst']=((1+(m[1:].max(1)>=m[0,1]-TOL).sum(0))/32769).tolist()
res['two_sided_direction_p']=((1+(abs(m[1:,1]-m[1:,0])>=abs(m[0,1]-m[0,0])-TOL).sum(0))/32769).tolist()
res['limits']='Correction covers best/worst direction only. No family-wide inference over earlier versions.'
loo=(v[:,:,1].sum(1)[:,None,:]-v[:,:,1])/2
res['leave_one_out']=loo[0].tolist()
res['worst_leave_one_out_min']=compare(loo[1:].min(1),loo[0].min(0))
res['two_endpoint_bonferroni_after_direction']=np.minimum(1,2*np.array(res['post_selection_upper_p_for_worst'])).tolist()
res['sha256']={f:sha(f) for f in ['reverse71.py','manifest70.json','sim69.npz']}
Path('result_V5_71.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(res))
