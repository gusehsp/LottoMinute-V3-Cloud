from max48 import *
def law(n,k,mass):
    # First ball hits with probability mass, remaining k-1 uniform from n-1.
    p=np.zeros(k+1)
    for a,w in [(0,1-mass),(1,mass)]:
        for j in range(k):
            p[j+a]+=w*comb(k-a,j)*comb(n-1-k+a,k-1-j)/comb(n-1,k-1)
    return np.diff(np.r_[0,p.cumsum()**5])
def run():
    # Full enumeration of ordered portfolios for n=4, k=2.
    q=np.array([.1,.2,.3,.4]);t=np.array(list(combinations(range(4),2)))
    idx=np.array(list(product(range(len(t)),repeat=5)))
    for win in t:
        m=np.isin(t,win).sum(1)
        ref=np.bincount(m[idx].max(1),weights=(q[t].sum(1)/3)[idx].prod(1),minlength=3)
        np.testing.assert_allclose(law(4,2,q[win].sum()),ref,atol=1e-12)
    h=history();p=.9/45+.1*signals(h[:-1])
    mass=np.take_along_axis(p,h[1:,:6],1).sum(1)
    model=np.array([law(45,6,x) for x in mass])
    uniform=law(45,6,6/45)
    np.testing.assert_allclose(model.sum(1),1)
    assert model.min()>=0
    ref=np.diff(np.r_[0,(np.cumsum([comb(6,j)*comb(39,6-j) for j in range(7)])/N)**5])
    np.testing.assert_allclose(uniform,ref,atol=1e-13)
    delta=(model-uniform)@np.arange(7)
    r=dict(scope='Conditional on observed draws, 5 independent tickets as sampled before any duplicate check; zero duplicates observed in sampled bundles. Not a forecast.',model=model.mean(0).tolist(),uniform=uniform.tolist(),model_mean=(model@np.arange(7)).mean(),uniform_mean=uniform@np.arange(7),difference=delta.mean(),block20_95=bootstrap(delta[:,None])[0],halves=[delta[:277].mean(),delta[277:].mean()],tests='6 outcomes x 7776 ordered bundles and uniform hypergeometric law',sha256=sha('exact48.py'))
    Path('expected_V5_48.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
