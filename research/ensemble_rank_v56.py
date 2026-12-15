import numpy as np

def combine(scores,outcomes,current):
    # Round-level rank correlation, shrink toward zero; no candidate-level pseudo replication.
    def rank(x):
        from scipy.stats import rankdata
        r=rankdata(x,axis=-1); r-=r.mean(axis=-1,keepdims=True)
        return r/(np.linalg.norm(r,axis=-1,keepdims=True)+1e-12)
    r=(rank(scores)*rank(outcomes)[:,None,:]).sum(-1)
    mu=r.mean(0); se=r.std(0,ddof=1)/np.sqrt(len(r))
    w=np.sign(mu)*np.maximum(abs(mu)-2*se,0)
    return w@current,w
