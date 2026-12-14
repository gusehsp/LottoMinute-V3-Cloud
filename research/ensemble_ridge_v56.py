import numpy as np

def combine(scores,outcomes,current):
    # Joint ridge fit accounts for correlated experts; zero intercept is uniform.
    x=np.moveaxis(scores,1,-1).reshape(-1,scores.shape[1]); y=outcomes.reshape(-1)
    beta=np.linalg.solve(x.T@x/len(y)+.25*np.eye(x.shape[1]),x.T@y/len(y))
    return beta@current,beta
