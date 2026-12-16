import numpy as np

def choose(c,noise,penalty):
    mask=np.eye(45,dtype=int)[c].sum(1); used=np.zeros(45,int); selected=[]
    for _ in range(5):
        score=noise-penalty*(mask@used);score[selected]=-np.inf
        k=int(score.argmax());selected.append(k);used+=mask[k]
    return selected
