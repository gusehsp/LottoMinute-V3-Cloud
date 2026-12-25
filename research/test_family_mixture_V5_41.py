"""Independent full-anchor-array comparison with sparse marginal shortcut."""
import sys,math,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
import family_mixture_V5_41 as m
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
h=m.read_history(p/'history_1254.csv')[m.WARM:]
checks=[]
for t in (0,49,249,554):
    for k in m.K:
        ii=m.ids(h[:t],k)
        cnt=np.bincount(ii.ravel(),minlength=m.M[k])
        logw=t*m.MISS+cnt[:,None]*m.DELTA[k];z=logsumexp(logw)
        w=np.exp(logw-z);q=(w*m.RHO).sum(1)
        incl=np.bincount(m.ANCH[k].ravel(),weights=np.repeat(q,k),minlength=m.N)
        baseline=(m.DRAW-k)/(m.N-k)
        direct=m.P0+(baseline-m.P0)*q.sum()+(1-baseline)*incl
        sparse,e=m.family_marg(ii,k)
        np.testing.assert_allclose(direct,sparse,rtol=0,atol=1e-11)
        np.testing.assert_allclose(e,z-math.log(m.M[k]*len(m.RHO)),rtol=0,atol=1e-10)
        checks.append({'t':t,'k':k,'max_marginal_abs_error':float(np.max(np.abs(direct-sparse)))})
print(json.dumps({'checks':checks,'passed':len(checks)},indent=2))
