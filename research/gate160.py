"""V16.0 independent single-ticket replay. Operational records are read-only."""
import sys,json,random,hashlib
from pathlib import Path
from math import comb
from collections import Counter
from datetime import datetime,timezone
from engine130 import load,digest,check,PIN
from prospective_eval import evaluate,validate_registration,read_result
from transfer131 import interval
from pool132 import tail

ROOT=Path(__file__).parent
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def bucket(g):
    return -1 if g is None else min(5,g.bit_length())

def replay(rows):
    last=[None]*45
    previous=[None]*45
    seen=Counter()
    successes=Counter()
    log=[]
    for r,g in enumerate(rows,1):
        gaps=[None if t is None else r-t-1 for t in last]
        cells=[(bucket(a),bucket(b)) for a,b in zip(gaps,previous)]
        if r>=103:
            order=list(range(45))
            random.Random(16001*10000+r).shuffle(order)
            order.sort(key=lambda i:(successes[cells[i]]+8)/(seen[cells[i]]+60),reverse=True)
            chosen=sorted(order[:6])
        truth=set(g[:6])
        if r>=103:
            log.append((r,chosen,len(truth.intersection(chosen)),g[6] in chosen))
        seen.update(cells)
        for i in truth:
            successes[cells[i]]+=1
            previous[i]=gaps[i]
            last[i]=r
    check(sum(seen.values())==45*len(rows) and sum(successes.values())==6*len(rows))
    return log

def stats(log):
    h=[r[2] for r in log]
    return dict(n=len(h),mean=round(sum(h)/len(h),7),
        hits=[sum(n>=k for n in h) for k in (3,4,5,6)],
        events=[[r,n,b] for r,g,n,b in log if n>=4])

def audit(rows):
    ref=read(ROOT/'summary144.json')
    plan=read(ROOT/'plan160.json')
    check(plan['comparison']==[701,1254] and plan['history']==[103,1254])
    check(digest(rows)==ref['history'] and len(rows)==1254)
    log=replay(rows)
    check(len(log)==1152)
    for t in [102,700,977,1253]:
        probe=replay(rows[:t]+[list(range(7))])
        check(probe[-1][:2]==log[t-102][:2])
    test=log[598:]
    prior={v['draw']:v['match'] for v in ref['events'] if v['ranks']['prior']==1}
    check(len(prior)==ref['models']['prior']['hits'][1])
    event={r:n for r,g,n,b in test if n>=4}
    wins=len(event.keys()-prior.keys())
    losses=len(prior.keys()-event.keys())
    fair=tail([11350/comb(45,6)]*554,len(event))
    paired=tail([.5]*(wins+losses),wins)
    halves=[stats(test[:277]),stats(test[277:])]
    base=ref['models']['prior']
    gate=dict(bothHalves=all(h['hits'][1]>b['hits'][1] for h,b in zip(halves,base['halves'])),
              fair=fair<=.025,paired=paired<=.025,five=stats(test)['hits'][2]>=base['hits'][2])
    return dict(history=ref['history'],ledger=digest(log),full=stats(log),early=stats(log[:598]),
        comparison=stats(test),halves=halves,prior=base['hits'],expected4=554*11350/comb(45,6),
        fairP=fair,pairedP=paired,wins=wins,losses=losses,gate=gate,
        decision='review only' if all(gate.values()) else 'retire',
        meanDelta=interval([n-.8 for r,g,n,b in test]))

def prospective(folder,now):
    plan=read(ROOT/'plan160.json')['prospective']
    reg=read(folder/'round_1257.json')
    validate_registration(reg)
    check(reg['registration_sha256']==PIN and reg['round']==1257)
    shadow=read(ROOT/'summary143.json')['shadow']
    check(shadow['round']==1257 and shadow['single']==plan['candidate']==[9,13,18,27,36,38])
    after=datetime.fromisoformat(reg['settlement_not_before_utc'].replace('Z','+00:00'))
    out=dict(round=1257,virtualOnly=True,spendKRW=0)
    if now<after:
        return dict(out,status='pending: too early')
    csv=folder/'verified_draw_1257.csv'
    record=folder/'settlement_1257.json'
    if not csv.exists() or not record.exists():
        return dict(out,status='pending: verified CSV and confirmed settlement required')
    saved=read(record)
    check(saved['source_confirmation']=='operator confirmed; not authenticated by program')
    check(after<=datetime.fromisoformat(saved['settled_at_utc'].replace('Z','+00:00'))<=now)
    check(hashlib.sha256(csv.read_bytes()).hexdigest()==saved['input_csv_sha256'])
    main,bonus=read_result(csv,1257,reg['draw_date_kst'])
    original=evaluate(reg,main,bonus)
    check(all(saved[k]==v for k,v in original.items()))
    def score(game):
        n=len(set(game)&set(main))
        return dict(main=n,bonus=bonus in game,four=n>=4,five=n>=5)
    return dict(out,status='confirmed record matched',single=score(shadow['single']),
                controlSingle=score(reg['control'][0]),portfolio=original['research'],
                portfolioControl=original['control'])

if __name__=='__main__':
    folder=Path(sys.argv[2])
    rows=load(Path(sys.argv[1]),folder)
    check(digest(rows)==read(ROOT/'summary143.json')['shadow']['historyHash'])
    out=audit(rows[:1254])
    if '--verify' in sys.argv:
        check(out==read(ROOT/'summary160.json'))
    print(json.dumps(out,indent=2))
    print(json.dumps(prospective(folder,datetime.now(timezone.utc))))
