import numpy as np

def combine(scores,outcomes,current):
    # Fit each expert's slope on completed rounds; zero slope is uniform.
    x=scores
    y=outcomes[:,None,:]
    slope=np.clip(np.mean(x*y,axis=(0,2))/(np.mean(x*x,axis=(0,2))+.25),0,1)
    calibrated=x*slope[None,:,None]
    loss=np.mean((calibrated-y)**2,axis=(0,2))
    w=np.exp(-8*(loss-loss.min()));w/=w.sum()
    return (w*slope)@current,w
