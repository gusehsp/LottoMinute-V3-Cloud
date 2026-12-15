import numpy as np

def combine(scores,outcomes,current,base):
    _,w=base(scores,outcomes,current)
    x=np.moveaxis(scores,1,-1)
    def fit(a,b):
        a=a.reshape(-1,x.shape[-1]); b=b.ravel()
        return np.linalg.solve(a.T@a/len(b)+2.5*np.eye(a.shape[1]),a.T@b/len(b))
    p=fit(x[:12],outcomes[:12]); q=fit(x[12:],outcomes[12:])
    w=w*((np.sign(p)==np.sign(q)) & (np.sign(p)==np.sign(w)))
    return w@current,w
