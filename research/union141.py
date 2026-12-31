"""Count unique outcomes giving >=5 matches across the 26 overlapping schedules."""
from collections import Counter,deque
from math import comb
from refresh141 import *

def audit_union(rows,bank):
    summary=json.loads((ROOT/'summary141.json').read_text(encoding='utf-8-sig'))
    check(digest(rows)==summary['history'] and digest(list(bank.items()))==summary['ledger'])
    active=Counter()
    recent=deque()
    hits={}
    target=0
    single=0
    for t in range(START,len(rows)):
        wins=set()
        for game in bank[t]['five']:
            code=sum(1<<x for x in game)
            wins.add(code)
            for old in game:
                for new in range(45):
                    if new not in game:
                        wins.add(code-(1<<old)+(1<<new))
        check(len(wins)==1175)
        recent.append(wins)
        active.update(wins)
        if len(recent)>26:
            for x in recent.popleft():
                active[x]-=1
                if not active[x]:
                    del active[x]
        if len(recent)<26:
            continue
        target+=len(active)
        single+=1175
        actual=sum(1<<x for x in rows[t][:6])
        if actual in active:
            hits[str(t+1)]=active[actual]
    check(hits==summary['eventsByRound'])
    return dict(observed=len(hits),expected=target/comb(45,6),singleExpected=single/comb(45,6),
                missing44=sum(44 in a['missed'] for a in summary['round1113'].values()))

if __name__=='__main__':
    rows=load(Path(sys.argv[1]),Path(sys.argv[2]))[:1254]
    bank={t:layouts(rows[t-52:t])[0] for t in range(START,len(rows))}
    print(audit_union(rows,bank))
