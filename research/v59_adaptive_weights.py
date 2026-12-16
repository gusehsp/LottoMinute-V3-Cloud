"""V5.9: choose a mixture using only completed historical scores."""
def choose_weight(completed_scores, weights=(0,.25,.5,.75,1), window=40):
    if not completed_scores:
        return .5
    rows=completed_scores[-window:]
    if any(len(row)!=len(weights) for row in rows):
        raise ValueError('score width mismatch')
    return weights[max(range(len(weights)), key=lambda i:sum(row[i] for row in rows))]

if __name__=='__main__':
    assert choose_weight([])==.5
    assert choose_weight([[0,0,0,0,1]])==1
    assert choose_weight([[1,0,0,0,0],[0,0,0,0,1]],window=1)==1
