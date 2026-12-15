import numpy as np

def combine(scores,outcomes,current):
    # Learn on past rounds only; validate on the last half against zero.
    x=np.asarray(scores); y=np.asarray(outcomes)
    n=len(x)//2
    w=np.mean(np.mean(x[:n]*y[:n,None,:],axis=-1),axis=0)
    w=np.clip(w,-.1,.1)
    pred=np.einsum('m,tmk->tk',w,x[n:])
    gain=np.mean(y[n:]**2-(y[n:]-pred)**2,axis=1)
    if gain.mean() <= 2*gain.std(ddof=1)/np.sqrt(len(gain)):
        w[:]=0
    return w@current,w
