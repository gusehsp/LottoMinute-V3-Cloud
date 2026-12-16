from statistics import mean, pstdev

def select_weight(past_scores, weights=(0,.25,.5,.75,1), penalty=.05, window=40):
    if not past_scores:
        return .5
    columns = list(zip(*past_scores[-window:]))
    if len(columns) != len(weights):
        raise ValueError('weight count mismatch')
    return weights[max(range(len(weights)), key=lambda i: mean(columns[i])-penalty*pstdev(columns[i]))]

if __name__ == '__main__':
    assert select_weight([]) == .5
    assert select_weight([[0,0,2,0,0]]) == .5
    assert select_weight([[0,0,2,0,1],[0,0,0,0,1]]) == 1
