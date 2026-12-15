import numpy as np

def conservative_gate(scores, outcomes, current, gated):
    x=np.moveaxis(scores,1,-1); y=outcomes; gains=[]
    for i in range(12,len(y)):
        a=x[:i].reshape(-1,x.shape[-1]); b=y[:i].ravel()
        beta=np.linalg.solve(a.T@a/len(b)+2.5*np.eye(a.shape[1]),a.T@b/len(b))
        gains.append(np.mean(y[i]**2-(y[i]-x[i]@beta)**2))
    if np.mean(gains)<=np.std(gains,ddof=1)/np.sqrt(len(gains)):
        return np.zeros(current.shape[1]),np.zeros(current.shape[0])
    return gated(scores,outcomes,current)
