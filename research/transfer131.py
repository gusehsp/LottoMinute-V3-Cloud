"""Retrospective paired transfer audit. Run from repository root."""
import csv, json, sys, random
from pathlib import Path
from statistics import mean
from engine130 import initial, predict, learn, load, check, grade, P, digest

ROOT = Path(__file__).parent
def encode(gs):
    return ''.join(f'{i+1:02d}' for g in gs for i in g)

def interval(values):
    # Resample contiguous 26-round blocks, trimming the last to maintain n.
    rng = random.Random(131)
    n = len(values)
    def sample():
        total = 0.
        for start in range(0,n,26):
            j = rng.randrange(n)
            total += sum(values[(j+i)%n] for i in range(min(26,n-start)))
        return total/n
    a = sorted(sample() for _ in range(5000))
    return [round(x,10) for x in (mean(values),a[124],a[4874])]

def audit(rows,seed,ledger):
    full, off = initial(), initial()
    shadow = initial()
    losses, records = [], []
    for t in range(1,1255):
        check(full['t']==off['t']==shadow['t']==t-1)
        a, ea = predict(full,seed)
        b, eb = predict(off,seed)
        c, _ = predict(shadow,seed)
        use = len(losses)>=52 and sum(losses[-52:])<0
        if seed==13001 and t>1:
            check(encode(a['games'])==ledger[t]['research'])
            check(encode(a['control'])==ledger[t]['random'])
        g = rows[t-1]
        # Fork just before today's update. Only err depends on rehearsal.
        # Detach all mutable arrays modified by learn.
        shadow = {k:v.copy() if isinstance(v,list) else v for k,v in full.items()}
        shadow['pairs'] = [r.copy() for r in full['pairs']]
        learn(shadow,g,a,ea,0)
        ra = learn(full,g,a,ea,12)
        rb = learn(off,g,b,eb,0)
        check(all(full[k]==shadow[k] for k in full if k!='err'))
        losses.append(ra['brier']-rb['brier'])
        if t<701:
            continue
        truth = set(g[:6])
        lc = sum((v-int(i in truth))**2 for i,v in enumerate(c['p']))/45
        scores = [ra['scores'][0],rb['scores'][0],grade(c['games'],truth,g[6]),
                  (ra if use else rb)['scores'][0],ra['scores'][1]]
        errors = [ra['brier'],rb['brier'],lc,(ra if use else rb)['brier'],P*(1-P)]
        records.append((scores,errors,use,len(set(ra['missed']).intersection(rb['missed'])),a['games']!=c['games']))
    def report(part):
        out = {}
        for i,key in enumerate(('full','off','skipLast','selector','random')):
            x = [r[0][i] for r in part]
            out[key] = dict(hits=[sum(v[0]>=k for v in x) for k in (3,4,5,6)],
                top2=sum(v[2] for v in x),meanHits=round(mean(v[1] for v in x)/5,6),
                brier=round(mean(r[1][i] for r in part),10))
        return out
    result = dict(all=report(records),selectedFull=sum(r[2] for r in records),
                  commonMiss=sum(r[3] for r in records),changedLast=sum(r[4] for r in records))
    if seed==13001:
        result.update(early=report(records[:277]),late=report(records[277:]),
            deltaBrier={k:interval([r[1][i]-r[1][j] for r in records])
              for k,i,j in [('fullMinusSkipLast',0,2),('fullMinusOff',0,1),
                            ('selectorMinusOff',3,1),('selectorMinusUniform',3,4)]})
    return result

if __name__=='__main__':
    rows = load(Path(sys.argv[1]) if len(sys.argv)>1 else Path('data/draws.csv'),
                Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'prospective')[:1254]
    ledger = {}
    for path in sorted((ROOT/'v13').glob('ledger_*.csv')):
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                t = int(r['round'])
                check(t not in ledger)
                ledger[t] = r
    out = dict(history=digest(rows),window=[701,1254],checked=1253)
    for seed in (13001,13002,13003):
        out[str(seed)] = audit(rows,seed,ledger)
    if '--verify' in sys.argv[3:]:
        check(out==json.loads((ROOT/'summary131.json').read_text()))
    print(json.dumps(out,indent=2))
