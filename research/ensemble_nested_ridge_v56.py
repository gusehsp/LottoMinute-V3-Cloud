import numpy as np

def combine(scores,outcomes,current):
    # Forward validation: first 12 rounds train, last 12 validate sequentially.
    x=np.moveaxis(scores,1,-1); y=outcomes
    def fit(n,lam):
        a=x[:n].reshape(-1,x.shape[-1]); b=y[:n].reshape(-1)
        return np.linalg.solve(a.T@a/len(b)+lam*np.eye(a.shape[1]),a.T@b/len(b))
    grid=(0.025,0.25,2.5,25.0)
    losses=[np.mean([np.mean((x[i]@fit(i,l)-y[i])**2) for i in range(12,len(y))]) for l in grid]
    # Include zero predictor as a genuine null model.
    null=np.mean(y[12:]**2)
    beta=fit(len(y),grid[int(np.argmin(losses))]) if min(losses)<null else np.zeros(x.shape[-1])
    return beta@current,beta
