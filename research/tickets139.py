"""V13.9: convert pair rankings into five disjoint tickets; retrospective only."""
import json,random,sys
from pathlib import Path
from itertools import combinations
from collections import Counter
from math import comb
from engine130 import load,check,grade,digest,group
from pool132 import report,SEEDS,tail

ROOT = Path(__file__).parent
IDS = list(range(45))
PAIRS = list(combinations(IDS,2))
W = (52,156,312)

def drift(hist,w):
    a = Counter(i for g in hist[-2*w:-w] for i in g[:6])
    b = Counter(i for g in hist[-w:] for i in g[:6])
    return sum((a[i]-b[i])**2 for i in IDS)/w

def scores(hist,w):
    c = Counter(p for g in hist[-w:] for p in combinations(g[:6],2))
    return {p:c[p]*(312//w) for p in PAIRS}

def pack(order,weights):
    # Seed each ticket with the best remaining pair, then grow it by total edge weight.
    remaining = set(IDS)
    tickets = []
    for _ in range(5):
        i,j = next((i,j) for i,j in order if i in remaining and j in remaining)
        ticket = [i,j]
        remaining.difference_update(ticket)
        while len(ticket)<6:
            def value(x):
                return sum(weights[min(x,y),max(x,y)] for y in ticket)
            x = max(sorted(remaining),key=value)
            ticket.append(x)
            remaining.remove(x)
        tickets.append(sorted(ticket))
    return tickets

def preserve(order,weights):
    # Reserve leading pairs before filling remaining slots. If joining two
    # occupied groups is infeasible, skip the edge and leave earlier pairs intact.
    gs = [[] for _ in range(5)]
    for i,j in order[:10]:
        touched = [k for k,g in enumerate(gs) if i in g or j in g]
        members = {i,j}
        for k in touched:
            members.update(gs[k])
        if len(members)>6:
            continue
        if touched:
            target = touched[0]
            for k in touched:
                gs[k]=[]
        else:
            target = min(range(5),key=lambda k:len(gs[k]))
            if len(gs[target])>4:
                continue
            members.update(gs[target])
        gs[target]=sorted(members)
    remaining=set(IDS)-set(sum(gs,[]))
    for g in gs:
        while len(g)<6:
            if not g:
                x = next(i for i,j in order if i in remaining and j in remaining)
            else:
                x = max(sorted(remaining),key=lambda i:sum(weights[min(i,j),max(i,j)] for j in g))
            g.append(x)
            remaining.remove(x)
        g.sort()
    check(all(len(g)==6 for g in gs))
    return gs

def ties(hist,start,stop):
    # Tie-break sensitivity for the top ten short-window pairs.
    totals = [0]*1000
    expected = fixed = tied = 0
    for t in range(start,stop,26):
        w = scores(hist[:t],52)
        ranked = sorted(PAIRS,key=w.get,reverse=True)
        cut = w[ranked[9]]
        sure = [p for p in ranked if w[p]>cut]
        border = [p for p in ranked if w[p]==cut]
        k = 10-len(sure)
        tied += len(border)>k
        c = Counter(p for g in hist[t:min(t+26,stop)] for p in combinations(g[:6],2))
        base = sum(c[p] for p in sure)
        fixed += sum(c[p] for p in ranked[:10])
        expected += base+k*sum(c[p] for p in border)/len(border)
        for i in range(len(totals)):
            draw = random.Random(13900000+2000*i+t).sample(border,k)
            totals[i] += base+sum(c[p] for p in draw)
    totals.sort()
    return dict(n=stop-start,fixed=fixed,uniform=(stop-start)*10/66,
                tieMean=round(expected,6),tiedBlocks=tied,
                tieRange=[totals[24],totals[974]])

def run(rows):
    old = json.loads((ROOT/'summary138.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==old['history'])
    methods = ('52','adaptive','blend','reserved')
    keys = list(methods)+[f'random{s}' for s in SEEDS]
    records = {key:[] for key in keys}
    trace = {key:[0,0,0,0] for key in methods}
    blocks = []
    for t in range(700,1254,26):
        hist = rows[:t]
        w = max(W,key=lambda x:drift(hist,x))
        a,b = scores(hist,52),scores(hist,w)
        weights = {'52':a,'adaptive':b,'blend':{p:a[p]+b[p] for p in PAIRS}}
        weights['reserved'] = a
        games,top,placed = {},{},{}
        for key,z in weights.items():
            order = sorted(PAIRS,key=z.get,reverse=True)
            games[key] = preserve(order,z) if key=='reserved' else pack(order,z)
            top[key] = set(order[:10])
            placed[key] = {p for g in games[key] for p in combinations(g,2)}
        for seed in SEEDS:
            games[f'random{seed}'] = group(random.Random(seed*10000+t).sample(IDS,30))
        check(all(len(gs)==5 and len(set(sum(gs,[])))==30 for gs in games.values()))
        blocks.append([t,w,games])
        for draw in rows[t:t+26]:
            truth = set(draw[:6])
            pairs = set(combinations(draw[:6],2))
            for key,gs in games.items():
                r = grade(gs,truth,draw[6])
                records[key].append(r)
                if key in methods:
                    matches = top[key]&pairs
                    kept = matches&placed[key]
                    trace[key][0] += len(matches)
                    trace[key][1] += len(kept)
                    trace[key][2] += sum(len(kept.intersection(combinations(g,2)))
                                         for g in gs if len(truth.intersection(g))>=4)
                    trace[key][3] += len(top[key]&placed[key])
    for k in methods[:2]:
        check(trace[k][0]==old['forecasts'][k]['ten'])
    check(all(len(rs)==554 for rs in records.values()))
    p4 = 5*sum(comb(6,k)*comb(39,6-k) for k in (4,5,6))/comb(45,6)
    out = dict(history=old['history'],ledgerHash=digest(blocks),trace=trace,
               fairFour=554*p4,models={},tieTest=ties(rows,700,1254),
               earlier=ties(rows,102,700))
    for k,rs in records.items():
        d = report(rs)
        d['fourTail'] = tail([p4]*554,d['hits'][1])
        d['fourHalves'] = [sum(x[0]>=4 for x in v) for v in (rs[:277],rs[277:])]
        out['models'][k] = d
    check(out['tieTest']['fixed']==trace['52'][0])
    return out

if __name__=='__main__':
    rows = load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    out = run(rows)
    if '--verify' in sys.argv:
        check(out==json.loads((ROOT/'summary139.json').read_text()))
    print(json.dumps(out,indent=2))
