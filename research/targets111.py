"""V11.1 exact paired rare outcomes; never generates or grades tickets."""
from progress110 import monitor,require
from pathlib import Path
from datetime import datetime,timezone
from itertools import combinations
from math import comb
from collections import Counter
import json,sys

N=comb(45,6)
BALLS=set(range(1,46))
def tails(port,other):
    own=set.union(*port)
    rival=set.union(*other)
    hist={k:Counter() for k in ('fourPlus','fivePlus','top2','first')}
    for g in port:
        # A six-ball outcome can hit >=4 on at most one disjoint ticket.
        for h in (4,5,6):
            for a in combinations(g,h):
                for b in combinations(BALLS-g,6-h):
                    draw=set(a+b)
                    delta=len(draw&own)-len(draw&rival)
                    both=max(len(draw&t) for t in other)
                    hist['fourPlus'][delta,both]+=39
                    if h>=5:
                        hist['fivePlus'][delta,both]+=39
                        hist['top2'][delta,both]+=39 if h==6 else 1
                    if h==6:hist['first'][delta,both]+=39
    return hist
def analyze(a,b):
    d=N*39
    left,right=tails(a,b),tails(b,a)
    out={}
    for name,h in [('fourPlus',4),('fivePlus',5),('top2',5),('first',6)]:
        if name=='top2':
            common=0
            for g in a:
                for x in BALLS-g:
                    seven=g|{x}
                    if any(t<=seven for t in b):common+=7
            require(common==sum(7*comb(45-len(g|t),7-len(g|t)) for g in a for t in b if len(g|t)<=7))
            count=5*39*7
        else:
            common=sum(v for (_,j),v in left[name].items() if j>=h)
            require(common==sum(v for (_,j),v in right[name].items() if j>=h))
            count=5*39*sum(comb(6,i)*comb(39,6-i) for i in range(h,7))
        def lead(hist):
            require(sum(hist.values())==count)
            return [sum(v for (i,_),v in hist.items() if (i>0)-(i<0)==s) for s in [1,0,-1]]
        out[name]=dict(perArm=count,both=common,onlyOneSpecifiedArm=count-common,
            neither=d-2*count+common,probability=count/d,
            researchLeadTieTrail=lead(left[name]),controlLeadTieTrail=lead(right[name]))
    return out
def run(root,now):
    status=monitor(root,now)
    pending=status['pending']
    future=None
    if pending:
        n=pending['round']
        r=json.loads((root/f'round_{n}.json').read_text(encoding='utf8'))
        a,b=([set(t) for t in r[k]] for k in ('research','control'))
        future=dict(round=n,overlap=[[len(g&t) for t in b] for g in a],
            outcomes=N*39,reference=analyze(a,b))
    # Existing settlements only. Do not reconstruct results from raw draw data.
    records=[]
    for row in status['rows']:
        s=json.loads((root/f"settlement_{row['round']}.json").read_text(encoding='utf8'))
        arms=[]
        for i,k in enumerate(('research','control')):
            v=s[k]
            require(v['first']+v['second']==row['top2'][i] and v['second'] in (0,1))
            require(0<=v['first']<=row['top2'][i]<=int(v['max_main_matches']>=5))
            require(v['first']==int(v['max_main_matches']==6))
            require(v['at_least_five']==int(v['max_main_matches']>=5))
            require(v['at_least_four']==int(v['max_main_matches']>=4))
            arms.append([row['top2'][i],v['at_least_five'],v['at_least_four'],v['max_main_matches']])
        records.append([row['round'],*arms])
    return dict(virtualOnly=True,completed=len(records),settled=records,pending=future)
if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'prospective'
    print(json.dumps(run(root,datetime.now(timezone.utc)),indent=2))
