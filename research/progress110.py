"""V11.0. Read-only monitor for the existing prospective series. No ticket generation."""
from pathlib import Path
from datetime import datetime, timezone
from math import comb, exp, log, fsum
from functools import lru_cache
import json, sys
from prospective_eval import registration_hash, validate_portfolio

PIN='506f857fb13dfabb5ba2de53bcad57702fde01191b801dc5351a3eae59823200'
LAM=(0.025,0.05,0.1,0.2,0.4)
def require(ok):
    if not ok: raise ValueError('Invalid registration, timeline or settlement')
def utc(s):
    d=datetime.fromisoformat(s.replace('Z','+00:00'))
    require(d.tzinfo is not None)
    return d
@lru_cache(None)
def null(m):
    # m exclusive numbers per arm. All other numbers contribute zero.
    require(0<=m<=15)
    ways=[0]*13
    for i in range(7):
        for j in range(7-i):
            ways[6+i-j]+=comb(m,i)*comb(m,j)*comb(45-2*m,6-i-j)
    require(sum(ways)==comb(45,6) and ways==ways[::-1])
    return [x/comb(45,6) for x in ways]
def update(logs,m,d):
    p=null(m)
    require(-6<=d<=6 and p[6+d]>0)
    return [v+l*d-log(fsum(q*exp(l*(i-6)) for i,q in enumerate(p))) for v,l in zip(logs,LAM)]
def monitor(root,now):
    logs=[0.]*len(LAM)
    rows=[]
    pending=None
    n=1257
    peak=1.
    while True:
        rp=root/f'round_{n}.json'
        sp=root/f'settlement_{n}.json'
        if not rp.exists():
            require(n>1257 and not sp.exists())
            break
        r=json.loads(rp.read_text(encoding='utf8'))
        digest=registration_hash(r)
        require(digest==r['registration_sha256'] and (n>1257 or digest==PIN))
        require(r['round']==n and r['history_through_round']==n-1 and r['virtual_only'] is True and r['spend_krw']==0)
        start=utc(r['settlement_not_before_utc'])
        require(utc(r['registered_at_utc'])<utc(r['freeze_deadline_utc'])<start)
        a,b=r['research'],r['control']
        for port in (a,b):validate_portfolio(port)
        m=len(set(sum(a,[]))-set(sum(b,[])))
        if not sp.exists():
            p=null(m)
            pending=dict(round=n,shared=30-m,exclusive=m,earliest=r['settlement_not_before_utc'],
                         fairWin=sum(p[7:]),fairTie=p[6],fairLose=sum(p[:6]),fairLeadTwoOrMore=sum(p[8:]))
            break
        s=json.loads(sp.read_text(encoding='utf8'))
        require(s['round']==n and s['registration_sha256']==digest and start<=utc(s['settled_at_utc'])<=now)
        totals=[]
        for arm in ('research','control'):
            t=s[arm]
            vals=[x['main_matches'] for x in t['tickets']]
            require(len(vals)==5 and all(type(v)==int and v>=0 for v in vals) and sum(vals)<=6)
            require(sum(vals)/5==t['mean_main_matches'] and max(vals)==t['max_main_matches'])
            totals.append(sum(vals))
        d=totals[0]-totals[1]
        require(abs(d/5-s['difference_mean_main_matches'])<1e-10)
        logs=update(logs,m,d)
        high=max(logs)
        logE=high+log(fsum(exp(v-high) for v in logs)/len(logs))
        peak=max(peak,exp(min(700,logE)))
        rows.append(dict(round=n,totals=totals,meanDifference=d/5,logE=logE,
                         top2=[s[k]['first']+s[k]['second'] for k in ('research','control')]))
        n+=1
    return dict(start=1257,completed=len(rows),pending=pending,rows=rows,
                meanDifference=fsum(x['meanDifference'] for x in rows)/len(rows) if rows else None,
                anytimePbound=1/peak if rows else None,signal=peak>=20)
def test():
    for m in range(16):
        probs=null(m)
        for j in range(len(LAM)):
            value=fsum(q*exp(update([0.]*len(LAM),m,i-6)[j]) for i,q in enumerate(probs) if q)
            require(abs(value-1)<1e-12)
    require(null(0)[6]==1)
    print('80 conditional expectation checks and identical-pool test passed')
if __name__=='__main__':
    if '--test' in sys.argv:test()
    else:
        root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'prospective'
        print(json.dumps(monitor(root,datetime.now(timezone.utc)),indent=2))
