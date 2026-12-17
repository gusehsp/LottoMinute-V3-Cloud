import numpy as np

def null_maxima(port,draw,rng,n=128):
    perms=np.argsort(rng.random((n,45)),axis=1)
    return np.isin(perms[:,port]+1,draw).sum(2).max(1)
