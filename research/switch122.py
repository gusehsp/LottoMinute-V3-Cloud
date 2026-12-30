"""V12.2. Replay the V12.1 selection rules, using only earlier rounds for switching."""
from pathlib import Path
import json,sys,subprocess
from math import comb,fsum
from collections import Counter
base=Path(__file__).parent
if '--audit' in sys.argv:
    source=json.loads(Path(sys.argv[sys.argv.index('--audit')+1]).read_text(encoding='utf-8-sig'))
else:
    raw=subprocess.check_output([sys.executable,str(base/'limit121.py'),sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv'])
    source=json.loads(raw)
ref=json.loads((base/'summary121.json').read_text())
assert all(source[k]==ref[k] for k in ('main','early','first','last'))
data=source['audit']
assert [r[0] for r in data]==list(range(527,1255))
ids={k:i for i,k in enumerate(source['main'],1)}
assert ids['base']==1 and ids['equal']==3 and ids['restore2']==15
def replay(records):
    out=[]
    for i in range(174,len(records)):
        selections=['base','equal','restore2','random']
        for span in (52,26,104):
            prior=records[i-span:i]
            # Positive net number recovery. Ties use the original.
            diff=sum(x[1][1]-x[15][1] for x in prior)
            selections.append('restore2' if diff>0 else 'base')
        recent=records[i-52:i]
        lead=sum((x[15][0]>=4)-(x[1][0]>=4) for x in recent)
        selections.append('restore2' if lead>0 else 'base')
        row=records[i]
        out.append([row[0],selections[4:],[row[ids[k]][:3] for k in selections]])
    return out
a=replay(data)
for t in (701,978,1254):
    fake=[r if r[0]<t else [r[0]]+[[0,6,0]]*15 for r in data]
    assert [x[1] for x in replay(fake) if x[0]<=t]==[x[1] for x in a if x[0]<=t]
names=['base','equal','restore2','random','recover52','recover26','recover104','four52']
def report(rows):
    def calc(i):
        v=[r[2][i] for r in rows]
        def paired(j,h):
            w=sum(r[2][i][0]>=h>r[2][j][0] for r in rows)
            l=sum(r[2][j][0]>=h>r[2][i][0] for r in rows)
            return [w,l,min(1.,2*sum(comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))]
        return dict(missed=sum(x[1] for x in v),mean=(6*len(v)-sum(x[1] for x in v))/(5*len(v)),
            hits=[sum(x[0]>=h for x in v) for h in (3,4,5,6)],top2=sum(x[2] for x in v),
            usesRestore=sum(r[1][i-4]=='restore2' for r in rows) if i>=4 else None,
            versus={names[j]:[paired(j,h) for h in (3,4,5)] for j in (0,2)})
    return {k:calc(i) for i,k in enumerate(names)}
full=report(a)
for k in names[:4]:
    assert all(full[k][key]==ref['main'][k][key] for key in ('hits','missed','top2'))
def seasons(rows):
    return [[r[0],r[1][0],r[2][0][0],r[2][2][0],r[2][4][0]] for r in rows if max(r[2][0][0],r[2][2][0])>=4]
print(json.dumps(dict(full=full,first=report(a[:277]),last=report(a[277:]),events=seasons(a),audit=a),separators=(',',':')))
