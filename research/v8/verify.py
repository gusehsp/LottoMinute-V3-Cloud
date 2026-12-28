"""Independent rolling verification, standard library only."""
import csv, sys, json, itertools
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
base=Path(__file__).parent
target=json.loads((base/'contexts.json').read_text())['actual']
with open(sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv') as f:
    data=[sorted(map(int,row[2:8])) for row in list(csv.reader(f))[1:1255]]
p=6/45
for k,label in enumerate(['single','pair','triple'],1):
    counts=defaultdict(Counter)
    n=Counter()
    gains=[]
    for t in range(1,len(data)):
        keys=list(itertools.combinations(data[t-1],k))
        if t>=500:
            pred=[sum((counts[key][i]+100*p)/(n[key]+100) for key in keys)/len(keys) for i in range(1,46)]
            assert abs(sum(pred)-6)<1e-10
            gains.append(mean((p-(j in data[t]))**2-(q-(j in data[t]))**2 for j,q in enumerate(pred,1)))
        for key in keys:
            counts[key].update(data[t])
            n[key]+=1
    assert len(gains)==754 and abs(mean(gains)-target[label])<1e-13
    print(label,mean(gains))
