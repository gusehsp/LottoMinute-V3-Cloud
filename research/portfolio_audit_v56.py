import numpy as np

def select(candidates, noise, penalty=0.15):
    """Exploratory diversity control; no outcome input."""
    c=np.asarray(candidates); s=np.asarray(noise).copy(); chosen=[]
    for _ in range(5):
        j=int(np.argmax(s)); chosen.append(j)
        s-=penalty*np.isin(c,c[j]).sum(axis=1); s[chosen]=-np.inf
    return np.array(chosen)
