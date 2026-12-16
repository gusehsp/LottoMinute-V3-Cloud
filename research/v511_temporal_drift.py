"""V5.11: temporal drift penalized weight selection."""
import numpy as np

def choose_weight(history, weights=(0,.25,.5,.75,1)):
    h=np.asarray(history,dtype=float)
    if len(h)<40:
        return .5
    h=h[-40:]
    score=h.mean(0)-.05*h.std(0)-.10*np.abs(h[-20:].mean(0)-h[:20].mean(0))
    return weights[int(np.argmax(score))]

if __name__ == '__main__':
    assert choose_weight([])==.5
    assert choose_weight(np.tile([0,1,2,3,4],(40,1)))==1
