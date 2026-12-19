"""Generate one frozen virtual experimental portfolio; never overwrite registration."""
import argparse
import csv
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from v517_predictive_likelihood import read_draws, weights
from prospective_eval import control, registration_hash, validate_registration


def weighted_subset(pool, w, k, rng):
    # Selection from weighted k-subsets; weight of a subset is product of its weights.
    n=len(pool)
    dp=[[1.0]+[0.0]*k for _ in range(n+1)]
    for i in range(n-1,-1,-1):
        dp[i]=[1.0]+[dp[i+1][j]+w[pool[i]]*dp[i+1][j-1] for j in range(1,k+1)]
    selected=[]
    remaining=k
    for i,x in enumerate(pool):
        if remaining==0: break
        prob=w[x]*dp[i+1][remaining-1]/dp[i][remaining]
        if rng.random()<min(1.0,prob):
            selected.append(x)
            remaining-=1
    assert len(selected)==k
    return selected


def portfolio(w, seed):
    rng=random.Random(seed)
    pool=list(range(45))
    games=[]
    for _ in range(5):
        ticket=weighted_subset(pool,w,6,rng)
        games.append(sorted(n+1 for n in ticket))
        pool=[n for n in pool if n not in ticket]
    assert len({n for t in games for n in t})==30
    return games


def main():
    p=argparse.ArgumentParser()
    p.add_argument('history',type=Path)
    p.add_argument('official_1255',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert len({n for g in portfolio([1.0]*45,1) for n in g})==30
    assert portfolio([1.0]*45,3)==portfolio([1.0]*45,3)
    history=read_draws(a.history)
    assert len(history)==1254
    with a.official_1255.open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==1 and int(rows[0]['round'])==1255 and rows[0]['date']=='20261219'
    last=tuple(int(rows[0][f'main_{i}'])-1 for i in range(1,7))
    bonus=int(rows[0]['bonus'])-1
    assert len(set(last+(bonus,)))==7 and all(0<=n<45 for n in last+(bonus,))
    history.append(last)
    selected=weights(history)['repeat_transition']
    r={'schema':1,'round':1256,'history_through_round':1255,'draw_date_kst':'2026-12-26',
       'registered_at_utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),
       'freeze_deadline_utc':'2026-12-26T00:00:00Z','settlement_not_before_utc':'2026-12-26T12:30:00Z',
       'source_history_git_blob_sha':'24f4fe77880b5bd2d7d8462c9d2757a1ede15bb1',
       'source_1255_git_blob_sha':'11344f05f01353bc613f0815f4eccd1cd263f426',
       'source_history_sha256':hashlib.sha256(a.history.read_bytes()).hexdigest(),
       'source_1255_sha256':hashlib.sha256(a.official_1255.read_bytes()).hexdigest(),
       'source_branch_head':'bd10214ad68e96dddb4a6d21ef7d15430677990a',
       'research_provenance':'V5.17 repeat_transition, selected on reused development history; evaluation likelihood below uniform. Experimental arm, not recommended numbers or established advantage.',
       'research_seed':125620261219,'research':portfolio(selected,125620261219),
       'control_seed':125620261220,'control':control(125620261220),
       'control_method':'Seeded uniform shuffle; five disjoint tickets, same within-portfolio overlap as experimental arm.',
       'model_weights':selected,'virtual_only':True,'spend_krw':0,
       'status':'preregistered; actual result pending',
       'analysis_plan':'Use frozen tickets and control once; compare all registered metrics; uniform remains benchmark; do not substitute or regenerate tickets.'}
    r['registration_sha256']=registration_hash(r)
    validate_registration(r)
    with a.output.open('x',encoding='utf-8') as f:
        json.dump(r,f,indent=2);f.write('\n')
    print('1256 validated',r['registration_sha256'])


if __name__=='__main__': main()
