"""Score only frozen V5 research tickets, never reconstructed backtests."""
import json
from pathlib import Path
from datetime import datetime,timezone

def score(tickets,draw):
    main=set(draw['main'])
    assert len(main)==6 and draw['bonus'] not in main
    assert len(tickets)==5 and len(set(sum(tickets,[])))==30
    assert all(len(g)==6 and all(1<=i<=45 for i in g) for g in tickets)
    counts=[len(main.intersection(t)) for t in tickets]
    bonus=[draw['bonus'] in t for t in tickets]
    ranks=[1 if k==6 else (2 if b else 3) if k==5 else 4 if k==4 else 5 if k==3 else None for k,b in zip(counts,bonus)]
    return dict(matches=counts,bonus=bonus,ranks=ranks,total=sum(counts),mean=sum(counts)/5,
                best=max(counts),first=ranks.count(1),second=ranks.count(2),
                atLeast5=sum(k>=5 for k in counts),atLeast4=sum(k>=4 for k in counts),
                fourBonus=sum(k==4 and b for k,b in zip(counts,bonus)))
data=json.loads(Path(__file__).with_name('registered.json').read_text())
report={}
for item in data:
    n=item['round']
    assert n not in report and datetime.fromisoformat(item['committed'])<datetime.fromisoformat(item['deadline'])
    if item['draw'] is None:
        report[n]='pending'
        continue
    assert datetime.now(timezone.utc)>=datetime.fromisoformat(item['settle'])
    assert item['draw']['round']==n
    report[n]={k:score(item[k],item['draw']) for k in ['research','control']}
print(json.dumps(report,indent=2))
