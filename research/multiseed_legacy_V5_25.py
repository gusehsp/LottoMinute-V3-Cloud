"""Retrospective seed-robustness audit, not independent future evaluation.
Run python multiseed_legacy_V5_25.py [input_dir]. Uses only historical rounds 701-1253.
Original V1 features and archived weights. Twelve new fixed RNG streams.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import ast,csv,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
seeds=list(range(52501,52513))
tree=ast.parse((P/'original_v1_run.py').read_text())
funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('load','features')]
assert len(funcs)==2
exec(compile(ast.Module(body=funcs,type_ignores=[]),'archived_pure_functions','exec'))
a=load();z,b,F=features(a)
with (P/'legacy_results.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
ids=np.array([int(r['version']) for r in rows]);assert len(rows)==2978 and np.all(ids==np.arange(10020001,10022979))
m=np.vstack([np.zeros(10),np.array([json.loads(r['weights']) for r in rows])])
prior=json.loads((P/'result_V5_24.json').read_text())
# Verify input byte lineage against replay archive.
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
for n in ['original_v1_run.py','history.csv','legacy_results.csv']:assert sha(n)==prior['input_sha256'][n]
# Defined before any new test simulation: original validation ranks only,
# fixed six discovered past winners (selection-biased diagnostic only).
order=np.lexsort((ids,-np.array([float(r['validation']) for r in rows])))
groups={'all_models':np.arange(1,len(m)),'validation_top_1':order[:1]+1,'validation_top_40':order[:40]+1,
        'past_winners_6':np.array([j+1 for j,r in enumerate(rows) if int(r['second_plus'])>0])}
assert len(groups['past_winners_6'])==6
# Extra diagnostic per seed: validation-only top 40 selected in the same seed.
# No test score enters selection; group selection happens at t == 1000.
R=253
def summarize(v):
 return {'portfolio_max':float(v[0]),'ticket_mean':float(v[1]),'four_plus':float(v[2]),'five_plus':float(v[3]),'second_plus':float(v[4])}
def per_round(h,win):
 return np.stack([h.max(1),h.mean(1),(h>=4).sum(1),(h>=5).sum(1),win.sum(1)],1)
def measure(h,win):return np.stack([h.max(1),h.mean(1),(h>=4).sum(1),(h>=5).sum(1),win.sum(1)],1)
stats=[]; paired={g:[] for g in [*groups,'new_validation_top_40']}; hits=[]; started=time.monotonic()
# Precompute biases (read-only), avoids repeated matrix multiplication.
biases=np.stack([m@F[t-100] for t in range(700,1253)])
for seed in seeds:
 val=np.zeros(len(m)); sums=np.zeros((len(m),5)); ctrl=np.zeros((R,5)); by={}
 active=dict(groups)
 for t in range(700,1253):
  if t==1000:
   rank=np.lexsort((ids,-val[1:]))
   active['new_validation_top_40']=rank[:40]+1
   by={g:np.zeros((R,5)) for g in active}
  for rep in (0,1):
   rng=np.random.default_rng(np.random.SeedSequence([seed,t,rep]))
   bias=biases[t-700]
   idx=np.argsort(bias+rng.gumbel(size=45),axis=1)[:,-30:][:,rng.permutation(30)].reshape(-1,5,6)
   assert idx.shape==(2979,5,6)
   h=z[t][idx].sum(-1);win=(h==6)|((h==5)&(idx==b[t]).any(-1))
   if t<1000:val+=h.max(1);continue
   met=measure(h,win);sums+=met
   ctrl[t-1000]+=met[0]/2
   for group,sel in active.items():by[group][t-1000]+=met[sel].mean(0)/2
   for j,k in zip(*np.where(win)):
    ticket=sorted(map(int,idx[j,k]+1));tier=1 if h[j,k]==6 else 2
    assert len(set(ticket)&set(a[t,1:7]))==int(h[j,k])
    assert tier==1 or int(a[t,7]) in ticket
    hits.append({'seed':seed,'version':int(ids[j-1]) if j else 'uniform','round':t+1,'rep':rep,'tier':tier,'ticket':ticket})
 seedr={'seed':seed,'uniform':summarize(ctrl.mean(0)),'groups':{}}
 for group,sel in active.items():
  delta=by[group]-ctrl;paired[group].append(delta)
  seedr['groups'][group]={'models':len(sel),'metrics':summarize(by[group].mean(0)), 'delta':summarize(delta.mean(0)),
     'second_plus_count':int(sums[sel,4].sum()),'first_count':sum(x['seed']==seed and x['tier']==1 and x['version'] in set(ids[sel-1]) for x in hits),
     'test_tickets':len(sel)*R*2*5}
 seedr['uniform']['second_plus_count']=int(sums[0,4])
 stats.append(seedr)
 print('seed',seed,'overall',seedr['groups']['all_models']['delta']['portfolio_max'],'rank2+',seedr['groups']['all_models']['second_plus_count'],flush=True)
# Round-clustered paired block bootstrap: average seed repeats within each round,
# then circular blocks of length 20; exploratory percentile intervals conditional on archived history.
rng=np.random.default_rng(525900);block=20;reps=4000
indices=(rng.integers(0,R,size=(reps,math.ceil(R/block),1))+np.arange(block))%R
indices=indices.reshape(reps,-1)[:,:R]
summary={}
for group,ds in paired.items():
 arr=np.stack(ds);meanround=arr.mean(0);est=meanround.mean(0);bs=meanround[indices].mean(1)
 metric_summary={}
 for k,name in enumerate(['portfolio_max','ticket_mean','four_plus','five_plus','second_plus']):
  lo,hi=np.quantile(bs[:,k],[.025,.975]);metric_summary[name]={'mean_delta':float(est[k]),'ci95':[float(lo),float(hi)],'positive_seeds':int((arr.mean(1)[:,k]>0).sum())}
 total=sum(s['groups'][group]['second_plus_count'] for s in stats);n=sum(s['groups'][group]['test_tickets'] for s in stats)
 summary[group]={'metrics':metric_summary,'observed_second_plus':total,'expected_second_plus_uniform_marginal':n*7/math.comb(45,6),'test_tickets':n}
unique={(x['round'],tuple(x['ticket']),x['tier']) for x in hits if x['version']!='uniform'}
rank_counts={str(k):sum(x['version']!='uniform' and x['tier']==k for x in hits) for k in [1,2]}
result={'version':'V5.25','scope':'reused historical rounds; different RNG streams not new draws; exploratory, no prospective inference',
'input_sha256':{n:sha(n) for n in ['original_v1_run.py','history.csv','legacy_results.csv','result_V5_24.json']},'seeds':seeds,
'validation_rounds':[701,1000],'test_rounds':[1001,1253],'models':len(rows),'uniform_control_tickets':len(seeds)*R*2*5,
'control_note':'Each seed/round shares a uniform same-stream reference across all weights; not N independent controls. Exact expected rare-event count uses ticket marginals, not iid p-values.',
'selection_note':'Original validation rank and new-seed validation rank determined only by archived validation values or rounds 701-1000; six previous winners chosen using test outcomes, so diagnostic only.',
'bootstrap_note':'Paired means across seed/model portfolios per historical round; circular moving block 20, 4000 replicates. Not simultaneous confidence bounds; exploratory, selection and historical reuse not corrected.',
'groups':summary,'per_seed':stats,'rank_counts':rank_counts,'unique_round_ticket_tier':len(unique),'numpy_version':np.__version__,'elapsed_seconds':round(time.monotonic()-started,2)}
(P/'result_V5_25.json').write_text(json.dumps(result,indent=2)+'\n')
(P/'events_V5_25.json').write_text(json.dumps(hits,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['groups','rank_counts','unique_round_ticket_tier','elapsed_seconds']},indent=2))
