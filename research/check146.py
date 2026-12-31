"""Validate the Node ledger and re-score every ticket against its prior draws."""
from engine130 import load,check,grade,digest
from pool132 import tail
from pathlib import Path
from collections import Counter
import sys,json

ROOT=Path(__file__).parent
rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
records=json.load(sys.stdin)
out=json.loads((ROOT/'summary146.json').read_text(encoding='utf-8-sig'))
check(digest(records)==out['ledger'] and digest(rows)==out['history'])
check(len(records)==1152)
past=[sum(1<<i for i in g[:6]) for g in rows]
labels=[k+str(i) for k in ('four','five') for i in (14601,14602,14603)]
totals=[Counter() for k in labels]
maxima=[0,0]
for t,(r,games,scores) in enumerate(records,102):
    check(r==t+1 and len(games)==len(scores)==6)
    actual=rows[t]
    counts=[]
    for j,g in enumerate(games):
        check(len(set(g))==len(g)==6 and min(g)>=0 and max(g)<45)
        mask=sum(1<<i for i in g)
        threshold=4+j//3
        counts.append(sum((mask&x).bit_count()>=threshold for x in past[:t]))
        hit=grade([g],set(actual[:6]),actual[6])[0]
        check(hit==scores[j])
        totals[j][hit]+=1
    for j in (0,1):
        value=counts[3*j]
        check(all(x==value for x in counts[j*3:j*3+3]))
        check(maxima[j]<=value<=maxima[j]+1 if t>102 else True)
        maxima[j]=value
    if t in [102,700,1253]:
        print(t,maxima)
for key,h in zip(labels,totals):
    observed=[sum(h[i] for i in range(k,7)) for k in (3,4,5,6)]
    check(observed==out['models'][key]['full']['hits'])
    print(key,observed,tail([11350/8145060]*len(records),observed[1]))
