import numpy as np
from portfolio_audit import select

def factorial(c, noise, score):
    return [np.argsort(noise)[-5:], np.argsort(noise+.25*score)[-5:], select(c,noise), select(c,noise+.25*score)]
