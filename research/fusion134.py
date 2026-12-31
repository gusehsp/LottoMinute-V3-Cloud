"""V13.4: causal ticket fusion, paired replay and five-hit failure accounting."""
from pathlib import Path
from math import comb
import json, random, sys
from engine130 import load, check, digest, group, grade
from pool132 import SEEDS, report
from quota133 import proportional
from transfer131 import interval

ROOT = Path(__file__).parent

def fuse(a,b):
    # Alternate complete tickets, deleting used numbers before each selection.
    used,gs = set(),[]
    for order in (a,b,a,b,a):
        g = [i for i in order if i not in used][:6]
        check(len(g)==6)
        gs.append(sorted(g))
        used.update(g)
    return gs

def breakdown(rs):
    d = report(rs)
    d['insufficient'] = sum(n<5 for h,n,b in rs)
    d['split'] = sum(n>=5 and h<5 for h,n,b in rs)
    check(d['split']+d['insufficient']+d['hits'][2]==554)
    d['zeroGivenPools'] = round(report_zero(rs),7)
    return d

def report_zero(rs):
    from pool132 import NULL
    q = 1
    for h,n,b in rs:
        q *= 1-NULL[n][2]
    return q

def replay(rows,seed,frozen):
    past,weights = [],[0]*12
    trans = [[0]*45 for _ in range(45)]
    count = [0]*45
    rs = {k:[] for k in ('quota','transition','fusion','rescue','uniform')}
    diff = []
    replaced = rescueGain = rescueLoss = 0
    missed = saved = dropped = added = lead = 0
    for t in range(1,1255):
        if t>=701:
            key = seed*10000+t
            order = list(range(45))
            random.Random(key).shuffle(order)
            games = {'uniform':group(order[:30])}
            bands = [min(3,sum(i in p for p in past)) for i in range(45)]
            score = [sum(w for w,p in zip(weights,past) if i in p) for i in range(45)]
            order.sort(key=score.__getitem__,reverse=True)
            pool = proportional(order,bands,random.Random(key+700000000))
            a = pool+[i for i in order if i not in pool]
            b = list(range(45))
            random.Random(key+900000000).shuffle(b)
            # Add 45 pseudo-observations at uniform probability to each row.
            prob = [sum((trans[j][i]+6)/(count[j]+45) for j in sorted(past[0]))
                    for i in range(45)]
            b.sort(key=prob.__getitem__,reverse=True)
            first = sum(diff[-52:])>0
            lead += first
            games.update(quota=group(pool),transition=group(b[:30]),
                         fusion=fuse(b,a) if first else fuse(a,b))
            outside = sorted(set(range(45))-set(pool)-set(b[:30]))
            rng = random.Random(key+600000000)
            k = min(3,len(outside))
            replaced += k
            flat = sum(games['fusion'],[])
            check(not set(flat).intersection(outside))
            for idx,num in zip(rng.sample(range(30),k),rng.sample(outside,k)):
                flat[idx] = num
            games['rescue'] = group(flat)
        draw = rows[t-1]
        truth = set(draw[:6])
        if t>=701:
            for name,gs in games.items():
                check(len(gs)==5 and all(len(g)==6 for g in gs) and len(set(sum(gs,[])))==30)
                rs[name].append(grade(gs,truth,draw[6]))
            diff.append(rs['transition'][-1][1]-rs['quota'][-1][1])
            c = set(sum(games['fusion'],[]))
            common = truth-set(pool)-set(b[:30])
            missed += len(common)
            saved += len(common & c)
            rescueGain += len(common & set(flat))
            rescueLoss += len((truth & c)-set(flat))
            dropped += len((truth-c)&set(pool))
            added += len((truth-set(pool))&c)
        if past:
            for j in past[0]:
                count[j] += 1
                for i in truth:
                    trans[j][i] += 1
        for j,p in enumerate(past):
            weights[j] += 5*len(p & truth)-4
        past = [truth]+past[:11]
    for k in ('quota','uniform'):
        check(report(rs[k])==frozen[str(seed)]['models'][k])
    check(all(sum(row)==6*n for row,n in zip(trans,count)))
    models = {k:breakdown(r) for k,r in rs.items()}
    check(models['fusion']['covered']==models['quota']['covered']+added-dropped)
    check(models['rescue']['covered']==models['fusion']['covered']+rescueGain-rescueLoss)
    return dict(rescueSlots=replaced,rescueGain=rescueGain,rescueLoss=rescueLoss,models=models,transitionFirst=lead,commonMiss=missed,
                commonSaved=saved,added=added,dropped=dropped),rs

if __name__=='__main__':
    rows = load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    frozen = json.loads((ROOT/'summary133.json').read_text(encoding='utf-8-sig'))
    check(frozen['history']==digest(rows))
    p5 = 5*(comb(6,5)*39+1)/comb(45,6)
    out = dict(history=digest(rows),window=[701,1254],fairFivePerDraw=p5,
               fairExpectedFive=554*p5,fairZero=(1-p5)**554,
               fairSixPool=554*comb(30,6)/comb(45,6))
    runs = []
    for seed in SEEDS:
        out[str(seed)],rs = replay(rows,seed,frozen)
        runs.append(rs)
    def compare(base,fn,model="fusion"):
        return interval([sum(fn(r[model][i])-fn(r[base][i]) for r in runs)/len(runs)
                         for i in range(554)])
    for base in ('quota','uniform'):
        out['vs_'+base] = dict(six=compare(base,lambda x:x[1]==6),
                               four=compare(base,lambda x:x[0]>=4),
                               covered=compare(base,lambda x:x[1]))
    out['rescueVsFusion'] = compare('fusion',lambda x:x[1],'rescue')
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary134.json').read_text()))
    print(json.dumps(out,indent=2))
