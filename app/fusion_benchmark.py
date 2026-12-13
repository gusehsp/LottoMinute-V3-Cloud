"""V5 experimental walk-forward benchmark; no purchases or future-number output."""
import random
import json
from collections import Counter
from pathlib import Path
from engine import move, DIRECTIONS
from research import read_draws, DEFAULT_DRAWS

def benchmark(draws):
    rng = random.Random(5001)
    freq, transitions, pairs = Counter(), Counter(), Counter()
    totals = {k: Counter() for k in ('uniform','frequency','transition','spatial','pair','fusion')}
    for i in range(1,len(draws)):
        prev = draws[i-1]['main']
        freq.update(prev)
        pairs.update((a,b) for a in prev for b in prev if a!=b)
        if i>1:
            transitions.update((a,b) for a in draws[i-2]['main'] for b in prev)
        actual=set(draws[i]['main'])
        spatial=Counter(n for d in DIRECTIONS for n in move(prev,d))
        scores={
            'frequency': {n:freq[n]/i for n in range(1,46)},
            'transition': {n:sum(transitions[a,n]/(freq[a]+20) for a in prev) for n in range(1,46)},
            'spatial': {n:spatial[n] for n in range(1,46)},
            'pair': {n:sum(pairs[a,n]/(freq[a]+20) for a in prev) for n in range(1,46)}
        }
        scores['fusion']={n:sum(s[n]/max(1e-9,max(s.values())) for s in scores.values()) for n in range(1,46)}
        for name in totals:
            order=list(range(1,46))
            rng.shuffle(order)
            if name!='uniform':
                order.sort(key=scores[name].get,reverse=True)
            # Same five disjoint six-number groups for every method.
            for j in range(5):
                hits=len(actual.intersection(order[6*j:6*j+6]))
                totals[name][hits]+=1
    return {'version':'5.0-experimental','rounds':len(draws)-1,'tickets_per_round':5,
            'models':{k:{'histogram':dict(v),'mean_hits':sum(h*c for h,c in v.items())/sum(v.values())} for k,v in totals.items()},
            'note':'Exploratory historical benchmark; not independent confirmation or evidence of predictive advantage.'}

if __name__=='__main__':
    print(json.dumps(benchmark(read_draws(DEFAULT_DRAWS,[])),indent=2))
