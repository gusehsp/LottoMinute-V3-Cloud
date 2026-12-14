import numpy as np

def combine(scores, outcomes, current):
    # Candidate-level ranking losses on completed rounds only; uniform is an expert.
    loss=np.mean((scores-outcomes[:,None,:])**2,axis=(0,2))
    w=np.exp(-8*(loss-loss.min())); w=w/w.sum()
    return w@current,w
