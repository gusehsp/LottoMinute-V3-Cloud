"""Exploratory Gamma-Poisson quadruple score, V10023386."""
from math import comb, log1p
from itertools import combinations
from collections import Counter

def quad_scores(history, candidates, prior=0.1):
    if prior <= 0:
        raise ValueError('prior must be positive')
    counts = Counter(q for row in history for q in combinations(sorted(row), 4))
    expected = len(history) * comb(6, 4) / comb(45, 4)
    return [sum(log1p(counts[q] / (expected + prior)) for q in combinations(sorted(row), 4)) for row in candidates]

if __name__ == '__main__':
    assert quad_scores([], [[1,2,3,4,5,6]]) == [0.0]
    a,b = quad_scores([[1,2,3,4,5,6]], [[1,2,3,4,5,6],[7,8,9,10,11,12]])
    assert a > b == 0
