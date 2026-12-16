"""Exploratory ablation of fixed weighted feature scores."""
from math import sqrt

def ablation(parts, weights=(1,.5,1,.5,.5)):
    if len(parts)!=len(weights) or not parts or len({len(p) for p in parts})!=1:
        raise ValueError('feature shape mismatch')
    weighted=[[w*x for x in p] for p,w in zip(parts,weights)]
    total=list(map(sum,zip(*weighted)))
    return [total]+[[x-y for x,y in zip(total,p)] for p in weighted]

if __name__=='__main__':
    assert ablation([[1,2],[3,4]],(1,1))==[[4,6],[3,4],[1,2]]
