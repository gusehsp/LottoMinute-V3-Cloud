"""Exact archived V1 historical replay. No new predictions or purchases.
Run: OPENBLAS_NUM_THREADS=1 python replay_legacy_V5_24.py [directory]
Inputs: V1 original source and history, finalized legacy CSV, V2 checkpoint DB.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import ast,csv,hashlib,json,math,sqlite3,sys,time
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Load only pure functions from the original archived program; no setup, DB writes, scheduling.
src=P/'original_v1_run.py'
tree=ast.parse(src.read_text())
funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('load','features')]
assert len(funcs)==2
exec(compile(ast.Module(body=funcs,type_ignores=[]),str(src),'exec'))
a=load();z,b,F=features(a)
with (P/'legacy_results.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
assert len(rows)==2978
ids=[int(r['version']) for r in rows]; assert ids==list(range(10020001,10022979))
db=sqlite3.connect((P/'research.sqlite').as_uri()+'?mode=ro',uri=True)
old={r[0]:r[1:] for r in db.execute('select * from models where version<=10022978')}
assert all(old[int(r['version'])][0]==r['weights'] for r in rows)
assert all(tuple(float(r[k]) for k in ('validation','test','baseline','four','five','second_plus','tickets'))==tuple(map(float,old[int(r['version'])][1:])) for r in rows)
m=np.vstack([np.zeros(10),np.array([json.loads(r['weights']) for r in rows])])
acc=np.zeros((len(m),2,5),int); hit_rows=[]; start=time.monotonic()
for t in range(700,1253):
 split=int(t>=1000); bias=m@F[t-100]
 for rep in range(2):
  # Exact V1 random-stream definition; same random stream for all archived weights.
  g=np.random.default_rng(17000000+t*31+rep)
  idx=np.argsort(bias+g.gumbel(size=45),axis=1)[:,-30:][:,g.permutation(30)].reshape(-1,5,6)
  h=z[t][idx].sum(-1); win=(h==6)|((h==5)&(idx==b[t]).any(-1))
  acc[:,split]+=np.stack([h.max(1),h.sum(1),(h>=4).sum(1),(h>=5).sum(1),win.sum(1)],1).astype(int)
  if split:
   for j,k in zip(*np.where(win)):
    ticket=sorted(map(int,idx[j,k]+1)); actual=list(map(int,a[t,1:7])); bonus=int(a[t,7])
    tier=1 if int(h[j,k])==6 else 2
    assert len(set(ticket)&set(actual))==int(h[j,k])
    assert tier==1 or bonus in ticket
    hit_rows.append(dict(version=ids[j-1] if j else 'uniform',round=t+1,rep=rep,ticket=ticket,winning=actual,bonus=bonus,main_matches=int(h[j,k]),tier=tier))
field_names=['validation','test','baseline','four','five','second_plus','tickets']
mismatches=[]; match_counts={k:0 for k in field_names}
for j,r in enumerate(rows,1):
 actual=[acc[j,0,0]/600,acc[j,1,0]/506,acc[0,1,0]/506,*map(int,acc[j,1,2:]),5530]
 for k,v in zip(field_names,actual):
  if float(r[k])==v:match_counts[k]+=1
  else:mismatches.append(dict(version=int(r['version']),field=k,archived=float(r[k]),replayed=float(v)))
rankhits=[x for x in hit_rows if x['version']!='uniform']
unique={(x['round'],tuple(x['ticket']),x['tier']) for x in rankhits}
# Feature causality checks at split boundaries and each reconstructed event:
# truncation keeps only the rows needed for target feature computation, then
# directly mutate target and later rows and compare that target feature.
checked=sorted({700,999,1000,1252}|{x['round']-1 for x in rankhits})
for t in checked:
 altered=a[:t+1].copy()
 altered[t,1:]=((altered[t,1:]+8)%45)+1
 _,_,short=features(altered)
 np.testing.assert_array_equal(short[t-100],F[t-100])
p=7/math.comb(45,6)
result=dict(version='V5.24',scope='retrospective V1 replay; shared random stream and historical rounds reused, not independent validation',input_sha256={n:sha(P/n) for n in ['original_v1_run.py','history.csv','legacy_results.csv','research.sqlite','LottoMinute_Windows_Setup.zip']},models=len(rows),rounds={'validation':[701,1000],'test':[1001,1253]},tickets_per_model={'validation':3000,'test':2530,'total':5530},archived_test_tickets=len(rows)*2530,archived_total_tickets=len(rows)*5530,field_match_counts=match_counts,mismatches=mismatches,all_fields_match=not mismatches,archived_reported_second_plus=sum(int(r['second_plus']) for r in rows),replayed_second_plus=len(rankhits),unique_round_ticket_tier=len(unique),rank_counts={str(k):sum(x['tier']==k for x in rankhits) for k in (1,2)},feature_causality_checks={'count':len(checked),'rounds':[t+1 for t in checked],'all_pass':True,'note':'Checks target feature; does not establish independently pre-registered model weights.'},events=hit_rows,uniform_test={'tickets':2530,'second_plus':int(acc[0,1,4]),'mean_portfolio_max':float(acc[0,1,0]/506)},model_mean_portfolio_max=float(acc[1:,1,0].mean()/506),reference={'fair_single_ticket_p_second_or_better':p,'expected_test_events_by_linearity':len(rows)*2530*p,'observed_to_expected':len(rankhits)/(len(rows)*2530*p),'note':'Expectation only; shared RNG and repeated rounds prevent iid binomial inference; no p-value claimed.'},checkpoint_original_event_rows={'events':db.execute('select count(*) from events').fetchone()[0],'hits':db.execute('select count(*) from hits').fetchone()[0]},numpy_version=np.__version__,elapsed_seconds=round(time.monotonic()-start,3))
(P/'result_V5_24.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
