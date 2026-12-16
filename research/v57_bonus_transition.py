"""Exploratory bonus-to-main transition; history only."""

def bonus_rates(history, prior=20):
    if not history or prior <= 0:
        raise ValueError('nonempty history and positive prior required')
    counts = [0]*45
    n = 0
    for prev, nxt in zip(history, history[1:]):
        if prev[6] == history[-1][6]:
            n += 1
            for k in nxt[:6]:
                counts[k-1] += 1
    return [(x+prior*6/45)/(n+prior) for x in counts]

if __name__ == '__main__':
    r = bonus_rates([[1,2,3,4,5,6,7]])
    assert abs(sum(r)-6)<1e-10
