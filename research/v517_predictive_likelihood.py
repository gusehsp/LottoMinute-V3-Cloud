"""Exploratory walk-forward likelihood audit; six-number weighted subsets.

Each probability distribution is normalized over all C(45,6) possible draws.
Under a fair independent draw, likelihood ratios form nonnegative martingales.
No lottery purchase or prospective performance claim.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

N, K = 45, 6
P = K/N
NAMES = ('hot25', 'cold25', 'hot100', 'cold100', 'hot250', 'cold250', 'repeat_transition')
LOG_NULL = -math.log(math.comb(N,K))


def read_draws(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    data = []
    for i, row in enumerate(rows, 1):
        main = tuple(int(row[f'main_{j}'])-1 for j in range(1,K+1))
        bonus = int(row['bonus'])-1
        if int(row['round']) != i or len(set(main+(bonus,))) != 7 or not all(0<=n<N for n in main+(bonus,)):
            raise ValueError(f'Invalid round {i}')
        data.append(main)
    return data


def elementary(w, k):
    e = [1.0]+[0.0]*k
    for x in w:
        for j in range(k,0,-1):
            e[j] += x*e[j-1]
    return e[k]


def distribution(w, draw, k=K):
    """log probability of exact subset plus exact marginal probabilities."""
    n = len(w)
    forward = [[1.0]+[0.0]*k]
    for x in w:
        prev=forward[-1]
        forward.append([1.0]+[prev[j]+x*prev[j-1] for j in range(1,k+1)])
    backward = [[1.0]+[0.0]*k for _ in range(n+1)]
    for i in range(n-1,-1,-1):
        nxt=backward[i+1]
        backward[i]=[1.0]+[nxt[j]+w[i]*nxt[j-1] for j in range(1,k+1)]
    z=forward[n][k]
    marg=[w[i]*sum(forward[i][j]*backward[i+1][k-1-j] for j in range(k))/z for i in range(n)]
    return sum(math.log(w[i]) for i in draw)-math.log(z),marg


def weights(history):
    """Every model reads only completed prefix. Fixed shrinkage 100 draws."""
    models={}
    for window in (25,100,250):
        recent=history[-window:]
        counts=[0]*N
        for t in recent:
            for n in t: counts[n]+=1
        p=[(c+100*P)/(len(recent)+100) for c in counts]
        w=[(x/(1-x))/(P/(1-P)) for x in p]
        models[f'hot{window}']=w
        models[f'cold{window}']=[1/x for x in w]
    # P(n appears again | n appeared in previous draw), pooled over prior transitions.
    hits=sum(len(set(a)&set(b)) for a,b in zip(history[:-1],history[1:]))
    opportunities=K*(len(history)-1)
    repeat=(hits+600*P)/(opportunities+600)
    # Odds ratio for recent members; one-step prefix only.
    ratio=(repeat/(1-repeat))/(P/(1-P))
    models['repeat_transition']=[ratio if i in history[-1] else 1.0 for i in range(N)]
    return models


def lse(values):
    m=max(values)
    return m+math.log(sum(math.exp(v-m) for v in values))


def brier(marg, draw):
    return sum((p-(i in draw))**2 for i,p in enumerate(marg))/N


def audit(data):
    if len(data)!=1254:
        raise ValueError('Audit intentionally locked to rounds 1..1254; independent round 1255 excluded')
    segments={'development':(201,900), 'reused_evaluation':(901,1254)}
    rows={}
    for group,(start,end) in segments.items():
        cum={n:0.0 for n in NAMES}; bs={n:0.0 for n in NAMES}
        mix_brier=0.0; max_mix=0.0; baseline_brier=0.0
        selected=max(rows['development']['models'],key=lambda n:rows['development']['models'][n]['log_likelihood_ratio']) if group!='development' else None
        for r in range(start,end+1):
            history=data[:r-1]; draw=data[r-1]
            w=weights(history)
            prior_z=lse(list(cum.values()))
            prior={n:math.exp(cum[n]-prior_z) for n in NAMES}
            mm=[0.0]*N
            for n in NAMES:
                logp,marg=distribution(w[n],draw)
                assert abs(sum(marg)-K)<1e-9
                bs[n]+=brier(marg,draw)
                for j in range(N): mm[j]+=prior[n]*marg[j]
                cum[n]+=logp-LOG_NULL
            mix_brier+=brier(mm,draw)
            baseline_brier+=brier([P]*N,draw)
            max_mix=max(max_mix,lse(list(cum.values()))-math.log(len(NAMES)))
        count=end-start+1
        mixture_log=lse(list(cum.values()))-math.log(len(NAMES))
        rows[group]={'rounds':[start,end], 'n':count,'uniform_brier':baseline_brier/count,
             'models':{n:{'log_likelihood_ratio':cum[n],'likelihood_ratio':math.exp(cum[n]),'mean_brier':bs[n]/count} for n in NAMES},
             'uniform_mixture':{'log_likelihood_ratio':mixture_log,'likelihood_ratio':math.exp(mixture_log),
             'maximum_likelihood_ratio':math.exp(max_mix),'mean_brier':mix_brier/count},
             'development_selected':selected,
             'selected_evaluation_metrics':None if selected is None else {'log_likelihood_ratio':cum[selected],'mean_brier':bs[selected]/count}}
    return rows


def self_test():
    from itertools import combinations
    w=[.7,1.2,2,3,4]
    all_sets=list(combinations(range(5),2))
    probs=[math.exp(distribution(w,s,2)[0]) for s in all_sets]
    assert abs(sum(probs)-1)<1e-12
    marg=distribution(w,all_sets[0],2)[1]
    assert all(abs(marg[i]-sum(p for p,s in zip(probs,all_sets) if i in s))<1e-12 for i in range(5))
    assert abs(elementary(w,2)-sum(w[a]*w[b] for a,b in all_sets))<1e-12
    logp,marg=distribution([1.0]*N,tuple(range(K)))
    assert abs(logp-LOG_NULL)<1e-12 and all(abs(x-P)<1e-12 for x in marg)
    fake=[tuple(range(K)),tuple(range(1,K+1))]*100
    before=weights(fake)
    extended=fake+[tuple(range(10,16))]
    assert weights(extended[:len(fake)])==before
    assert set(before)==set(NAMES)
    assert all(0<x<math.inf for w in before.values() for x in w)
    return 5


def main():
    p=argparse.ArgumentParser()
    p.add_argument('draws',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    tests=self_test()
    data=read_draws(args.draws)
    result={'version':'V5.17','classification':'reused historical exploration, not independent prospective validation',
            'source_sha256':hashlib.sha256(args.draws.read_bytes()).hexdigest(),
            'data_cutoff':1254,'preserved_prospective_round':1255,'self_test_groups':tests,
            'method':'Exact normalized weighted six-subset likelihood, sequential mixture of seven fixed candidate models, Brier score, development-only selection.',
            'caution':'Historical data and many prior model searches reused. Likelihood ratios here descriptive, not confirmatory. No evidence by itself of rank-two advantage.',
            'results':audit(data)}
    result['recommendation']='uniform baseline remains default; test future frozen model only as experiment'
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
