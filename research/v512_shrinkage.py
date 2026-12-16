"""V10023393: shrink model contribution relative to fixed Gumbel noise."""
import numpy as np

def select(noise, movement, quad, strength, n=5):
    if not 0 <= strength <= 1:
        raise ValueError('strength must be in [0,1]')
    f = .5*np.asarray(movement)+.5*np.asarray(quad)
    f = (f-f.mean())/(f.std()+1e-9)
    return np.argsort(np.asarray(noise)+.25*strength*f)[-n:]

if __name__ == '__main__':
    noise=np.arange(10.)
    assert np.array_equal(select(noise,noise,-noise,0),np.argsort(noise)[-5:])
