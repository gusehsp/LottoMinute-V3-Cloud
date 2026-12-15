import numpy as np
def combine(scores,outcomes,current):
    x=np.asarray(scores); y=np.asarray(outcomes)
    loss=np.mean((y[:,None,:]-.1*x)**2,axis=-1)
    gain=loss[:,-1:]-loss
    lower=gain.mean(0)-3*gain.std(0,ddof=1)/np.sqrt(len(gain))
    w=np.maximum(lower,0); w[-1]=0
    if w.sum()==0: w[-1]=1
    else: w/=w.sum()
    return .1*w@current,w
