import numpy as np
from ensemble_nested_ridge_v56 import combine as nested

def combine(scores,outcomes,current):
    x=np.moveaxis(scores,1,-1); y=outcomes
    gains=[]
    for i in range(12,len(y)):
        a=x[:i].reshape(-1,x.shape[-1]); b=y[:i].ravel()
        beta=np.linalg.solve(a.T@a/len(b)+2.5*np.eye(a.shape[1]),a.T@b/len(b))
        gains.append(np.mean(y[i]**2-(y[i]-x[i]@beta)**2))
    if min(np.mean(gains[:6]),np.mean(gains[6:]))<=0:
        return np.zeros(current.shape[1]),np.zeros(current.shape[0])
    return nested(scores,outcomes,current)
