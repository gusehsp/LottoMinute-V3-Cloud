import numpy as np
def combine(scores,outcomes,current):
    x=np.asarray(scores); y=np.asarray(outcomes)
    loss=np.mean((y[:,None,:]-.1*x)**2,axis=-1)
    logw=-np.sum(loss-loss[:,-1:],axis=0)
    w=np.exp(logw-logw.max()); w/=w.sum()
    return .1*w@current,w
