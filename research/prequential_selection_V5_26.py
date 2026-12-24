"""V5.26 nested, chronological model-selection audit on reused history.
Run: python prequential_selection_V5_26.py [input_directory].
No prospective predictions; exactly five disjoint tickets per evaluated portfolio.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import ast,csv,json,hashlib,math,time,sys
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
prior=json.loads((P/'summary_V5_25.json').read_text())
for n in ('original_v1_run.py','history.csv','legacy_results.csv'):assert sha(n)==prior['input_sha256'][n]
tree=ast.parse((P/'original_v1_run.py').read_text())
fun=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('load','features')]
assert len(fun)==2
exec(compile(ast.Module(body=fun,type_ignores=[]),'original_functions','exec'))
a=load();z,b,F=features(a)
with (P/'legacy_results.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
ids=np.array([int(r['version']) for r in rows]);assert np.array_equal(ids,np.arange(10020001,10022979))
m=np.vstack([np.zeros(10),np.array([json.loads(r['weights']) for r in rows])])
# Protocol fixed before scoring: 4 training seeds, 8 disjoint evaluation seeds.
train_seeds=list(range(52601,52605));test_seeds=list(range(52611,52619))
assert not set(train_seeds)&set(test_seeds)
rules=[(w,k) for w in (60,120,240) for k in (1,40)]
labels=[f'W{w}_K{k}' for w,k in rules]
first=700;preq=940;test=1000;end=1253;R=end-test
started=time.monotonic()
scores=np.zeros((end-first,len(m)),np.float64)
def tickets(weights,t,seed,rep):
 g=np.random.default_rng(np.random.SeedSequence([seed,t,rep]))
 bias=weights@F[t-100]
 return np.argsort(bias+g.gumbel(size=45),axis=1)[:,-30:][:,g.permutation(30)].reshape(-1,5,6)
for seed in train_seeds:
 for t in range(first,end):
  for rep in (0,1):
   idx=tickets(m,t,seed,rep)
   scores[t-first]+=z[t][idx].sum(-1).mean(1)/(len(train_seeds)*2)
 print('training seed',seed,flush=True)
# At target t, selection only uses prior score indices [t-w,t).
# Meta-rule is updated every 20 test rounds using past 60 prequential training-seed scores.
def selection(s):
 prefix=np.vstack([np.zeros((1,len(m))),np.cumsum(s,axis=0)])
 picks=[];prev=np.zeros((end-preq,len(rules)));meta=[];choices=[];q=0
 for t in range(preq,end):
  candidates=[]
  for j,(w,k) in enumerate(rules):
   v=(prefix[t-first]-prefix[t-first-w])[1:]/w
   rank=np.lexsort((ids,-v));sel=rank[:k]+1
   candidates.append(sel)
  picks.append(candidates)
  if t>=test and (t-test)%20==0:
   prior_scores=prev[t-preq-60:t-preq].mean(0)
   q=int(np.argmax(prior_scores))
   choices.append({'start_round':t+1,'end_round':min(t+20,end),'rule':labels[q],
     'meta_training_rounds':[t-59,t],'prior_scores':dict(zip(labels,map(float,prior_scores)))})
  meta.append(q if t>=test else -1)
  for j,sel in enumerate(candidates):prev[t-preq,j]=s[t-first,sel].mean()
 return picks,np.array(meta),choices
picks,meta,choices=selection(scores)
# Perturb target and entire future training-score rows; target selection MUST remain identical.
cuts=[1000,1020,1060,1120,1180,1240,1252]
rng=np.random.default_rng(52690)
for t in cuts:
 altered=scores.copy();altered[t-first:]=rng.random(altered[t-first:].shape)*6
 pp,mm,_=selection(altered)
 for u in range(preq,t+1):
  assert mm[u-preq]==meta[u-preq]
  assert all(np.array_equal(x,y) for x,y in zip(pp[u-preq],picks[u-preq]))
# All candidate strategies get exactly the same five-ticket exposure, not 40x ticket budget.
# For K=40 one of the selected model weights is sampled uniformly using separate predeclared RNG.
names=['uniform',*labels,'nested_adaptive']
metrics=['ticket_mean','portfolio_max','four_plus','five_plus','second_plus']
out=np.zeros((len(test_seeds),R,len(names),len(metrics)))
event_log=[]
selection_log=[]
for si,seed in enumerate(test_seeds):
 for t in range(test,end):
  p=picks[t-preq];q=meta[t-preq]
  for rep in (0,1):
   choose=np.random.default_rng(np.random.SeedSequence([52699,seed,t,rep]))
   u=choose.random()
   model_idx=[0]+[int(sel[min(int(u*len(sel)),len(sel)-1)]) for sel in p]
   model_idx.append(model_idx[q+1])
   idx=tickets(m[model_idx],t,seed,rep)
   h=z[t][idx].sum(-1);win=(h==6)|((h==5)&(idx==b[t]).any(-1))
   data=np.stack([h.mean(1),h.max(1),(h>=4).sum(1),(h>=5).sum(1),win.sum(1)],axis=1)
   out[si,t-test]+=data/2
   for j,k in zip(*np.where(win)):
    event_log.append({'seed':seed,'round':t+1,'rep':rep,'rule':names[j],'version':int(ids[model_idx[j]-1]) if j else 'uniform','tier':1 if h[j,k]==6 else 2})
   selection_log.append({'seed':seed,'round':t+1,'rep':rep,'meta_rule':labels[q],'model_version':int(ids[model_idx[-1]-1])})
 print('evaluation seed',seed,flush=True)
# Audits.
assert len(selection_log)==len(test_seeds)*R*2
assert out.shape==(8,253,8,5)
assert np.all(out>=0)
# circular round-clustered block bootstrap; average across seeds before resampling
block=20;B=5000;g=np.random.default_rng(52691)
indices=((g.integers(0,R,size=(B,math.ceil(R/block),1))+np.arange(block))%R).reshape(B,-1)[:,:R]
stats={}
for j,name in enumerate(names):
 obs=out[:,:,j,:].mean((0,1));paired=(out[:,:,j,:]-out[:,:,0,:]);d=paired.mean(0);bs=d[indices].mean(1)
 stat={'test_tickets':len(test_seeds)*R*2*5,'ticket_mean':float(obs[0]),'portfolio_max':float(obs[1]),'four_plus':int(round(obs[2]*len(test_seeds)*R*2)),'five_plus':int(round(obs[3]*len(test_seeds)*R*2)),'second_plus':int(round(obs[4]*len(test_seeds)*R*2)),
 'paired_delta':{key:{'mean':float(d[:,k].mean()),'ci95':list(map(float,np.quantile(bs[:,k],[.025,.975]))),'positive_seeds':int((paired.mean(1)[:,k]>0).sum())} for k,key in enumerate(metrics)}}
 # Seven non-uniform strategies, one primary metric. Bonferroni percentile
 # intervals for the paired ticket mean; separate exact fair mean comparison.
 alpha=.05/7
 absround=out[:,:,j,0].mean(0)-.8
 absboot=absround[indices].mean(1)
 stat['primary_ticket_mean_adjusted']={'paired_vs_sampled_uniform':list(map(float,np.quantile(bs[:,0],[alpha/2,1-alpha/2]))),'vs_exact_fair_mean_delta':float(absround.mean()),'vs_exact_fair_mean_ci95':list(map(float,np.quantile(absboot,[.025,.975]))),'vs_exact_fair_mean_bonferroni_ci':list(map(float,np.quantile(absboot,[alpha/2,1-alpha/2])))}
 stats[name]=stat
# Hindsight best rule explicitly NOT a live selection; contrast same samples.
hindsight=max(labels,key=lambda x:stats[x]['ticket_mean'])
result={'version':'V5.26','scope':'reused historical rounds; chronological selection only, not independent future tests','input_sha256':{n:sha(n) for n in ['original_v1_run.py','history.csv','legacy_results.csv','summary_V5_25.json']},'training_seeds':train_seeds,'evaluation_seeds':test_seeds,'archived_models':len(ids),'protocol':{'training_range':[701,1253],'prequential_rule_history_start':941,'evaluation_range':[1001,1253],'windows':[60,120,240],'top_k':[1,40],'meta_update_rounds':20,'meta_score_prior_rounds':60,'criterion':'average main-number matches per ticket from earlier training-seed outcomes; top K=40 picks one model uniformly for same five-ticket budget','rank_tie':'lower version; meta tie fixed rule order'},'meta_choices':choices,'causality_tests':{'cut_rounds':[t+1 for t in cuts],'all_pass':True},'metrics':stats,'hindsight_best_rule':hindsight,'hindsight_note':'selected on evaluation outcomes; inadmissible for prospective performance','bootstrap':'5000 circular block-20 samples clustered by historical round after averaging seeds; exploratory pointwise intervals; Bonferroni percentile intervals for seven candidate primary ticket means, separately for paired reference and exact .8 reference; no claim of independent validation; zero rare-event interval not a probability bound','exact_uniform_expectation_per_arm':{'main_matches_per_ticket':.8,'second_plus':len(test_seeds)*R*2*5*7/math.comb(45,6)},'event_log':event_log,'elapsed_seconds':round(time.monotonic()-started,2),'numpy_version':np.__version__}
np.savez_compressed(P/'round_seed_metrics.npz',metrics=out,seed_ids=np.array(test_seeds),round_ids=np.arange(test+1,end+1),strategy_names=np.array(names),metric_names=np.array(metrics))
(P/'result_V5_26.json').write_text(json.dumps(result,indent=2)+'\n')
with (P/'selection_log.csv').open('w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=list(selection_log[0]));wr.writeheader();wr.writerows(selection_log)
print(json.dumps({k:result[k] for k in ['metrics','hindsight_best_rule','causality_tests','elapsed_seconds']},indent=2),flush=True)
