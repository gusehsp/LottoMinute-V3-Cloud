"""Conditional synthetic fair-draw null audit for V5.26 primary metric.
Fixed archived weights and historical feature path; artificial outcomes replace
ALL scoring outcomes; chronological model and meta selection re-fit in each null.
Not a full end-to-end synthetic feature retraining or prospective forecast.
Run python conditional_null_V5_27.py [input_dir].
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import ast,csv,json,hashlib,time,math,sys
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
prior=json.loads((P/'result_V5_26.json').read_text())
for n in ('original_v1_run.py','history.csv','legacy_results.csv'):assert sha(n)==prior['input_sha256'][n]
tree=ast.parse((P/'original_v1_run.py').read_text())
fun=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('load','features')]
exec(compile(ast.Module(body=fun,type_ignores=[]),'archived_functions','exec'))
a=load();z,b,F=features(a)
with (P/'legacy_results.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
ids=np.array([int(r['version']) for r in rows]);assert np.array_equal(ids,np.arange(10020001,10022979))
m=np.vstack([np.zeros(10),np.array([json.loads(r['weights']) for r in rows])])
train_seeds=prior['training_seeds'];eval_seeds=prior['evaluation_seeds']
first=700;preq=940;test=1000;end=1253;R=end-test;N=end-first
windows=(60,120,240);labels=['uniform','W60_K1','W60_K40','W120_K1','W120_K40','W240_K1','W240_K40','nested_adaptive']
# 128 predeclared null histories, all scored with same full model bank, rules and seed budgets.
null_seeds=list(range(527001,527129));started=time.monotonic()
bit=np.left_shift(np.uint64(1),np.arange(45,dtype=np.uint64))
def union_masks(t,seed,rep,bias):
 g=np.random.default_rng(np.random.SeedSequence([seed,t,rep]))
 idx=np.argsort(bias+g.gumbel(size=45),axis=1)[:,-30:][:,g.permutation(30)]
 mask=np.bitwise_or.reduce(bit[idx],axis=1)
 assert np.all(np.bitwise_count(mask)==30)
 return mask
# Union mask suffices for average main matches per ticket across disjoint five tickets.
# Eight training streams and sixteen evaluation streams, exact V5.26 RNG.
T=np.empty((N,len(train_seeds)*2,len(m)),dtype=np.uint64)
E=np.empty((R,len(eval_seeds)*2,len(m)),dtype=np.uint64)
U=np.empty((R,len(eval_seeds)*2),dtype=np.float64)
for t in range(first,end):
 bias=m@F[t-100]
 for i,s in enumerate(train_seeds):
  for rep in (0,1):T[t-first,2*i+rep]=union_masks(t,s,rep,bias)
 if t>=test:
  for i,s in enumerate(eval_seeds):
   for rep in (0,1):
    E[t-test,2*i+rep]=union_masks(t,s,rep,bias)
    U[t-test,2*i+rep]=np.random.default_rng(np.random.SeedSequence([52699,s,t,rep])).random()
print('fixed forecast bank prepared',T.shape,E.shape,flush=True)
# Match np.lexsort((ids,-v)) exactly, including ties at top-40 cutoff.
def top40(v):
 cutoff=np.partition(v,-40)[-40]
 greater=np.flatnonzero(v>cutoff);ties=np.flatnonzero(v==cutoff)[:40-len(greater)]
 k=np.concatenate([greater,ties]);assert len(k)==40
 return k[np.lexsort((ids[k],-v[k]))]+1
def run(drawmask):
 # Accumulate in original stream order to preserve floating tie semantics.
 sc=np.zeros((N,len(m)))
 for stream in range(T.shape[1]):
  sc+=np.bitwise_count(T[:,stream,:]&drawmask[:,None])/5/(len(train_seeds)*2)
 prefix=np.vstack([np.zeros((1,len(m))),np.cumsum(sc,axis=0)])
 hist=np.zeros((end-preq,6));q=0;meta=[]
 per=np.zeros((R,8))
 for t in range(preq,end):
  sels=[]
  for w in windows:
   v=(prefix[t-first]-prefix[t-first-w])[1:]/w
   rank=top40(v);sels.extend([rank[:1],rank])
  if t>=test:
   rt=t-test
   if rt%20==0:
    q=int(np.argmax(hist[t-preq-60:t-preq].mean(0)));meta.append(q)
   # one model per 5-ticket portfolio; same U for candidate groups.
   idx=np.stack([np.zeros(len(U[rt]),dtype=int)]+[sel[np.minimum((U[rt]*len(sel)).astype(int),len(sel)-1)] for sel in sels],axis=1)
   idx=np.concatenate([idx,idx[:,q+1:q+2]],axis=1)
   ms=E[rt,np.arange(len(U[rt]))[:,None],idx]
   per[rt]=np.bitwise_count(ms&drawmask[t-first]).mean(0)/5
  for c,sel in enumerate(sels):hist[t-preq,c]=sc[t-first,sel].mean()
 return per,meta
actualmask=np.bitwise_or.reduce(bit[a[first:end,1:7]-1],axis=1)
observed,obs_policy=run(actualmask)
ref=np.array([prior['metrics'][k]['ticket_mean'] for k in labels])
np.testing.assert_allclose(observed.mean(0),ref,rtol=0,atol=1e-12)
assert [labels[q+1] for q in obs_policy]==[x['rule'] for x in prior['meta_choices']]
print('actual 8 arm scores and 13 model-selection blocks reproduced',flush=True)
# Each artificial outcome uniformly samples 6 distinct main numbers, independent across rounds.
# Reuse a predictable fixed historical feature path as covariates; no null outcome enters features.
def fair_history(seed):
 g=np.random.default_rng(seed)
 idx=np.argpartition(g.random((N,45)),5,axis=1)[:,:6]
 masks=np.bitwise_or.reduce(bit[idx],axis=1);assert np.all(np.bitwise_count(masks)==6)
 return masks
records=[]
for i,s in enumerate(null_seeds):
 per,pol=run(fair_history(s))
 means=per.mean(0);delta=means[1:]-means[0]
 records.append({'seed':s,'means':means.tolist(),'paired_deltas':delta.tolist(),'meta_policy':[labels[x+1] for x in pol]})
 if (i+1)%16==0:print('null histories',i+1,'/',len(null_seeds),flush=True)
M=np.array([r['means'] for r in records]);D=M[:,1:]-M[:,0,None]
obs=observed.mean(0);dobs=obs[1:]-obs[0]
# Empirical finite simulation exceedance; conditional experiment not unconditional p-value.
def tail(sims,v):return {'exceedances':int((sims>=v).sum()),'plus_one_tail':float((1+(sims>=v).sum())/(len(sims)+1))}
out={}
for j,name in enumerate(labels):
 q=np.quantile(M[:,j],[.025,.5,.975])
 out[name]={'observed_mean':float(obs[j]),'null_mean':float(M[:,j].mean()),'null_sd':float(M[:,j].std(ddof=1)),'null_quantiles':q.tolist(),'exact_fair_mean':.8,'absolute_tail':tail(M[:,j],obs[j])}
 if j:
  out[name].update(observed_paired_delta=float(dobs[j-1]),null_paired_quantiles=np.quantile(D[:,j-1],[.025,.5,.975]).tolist(),paired_tail=tail(D[:,j-1],dobs[j-1]),max7_paired_tail=tail(D.max(1),dobs[j-1]))
result={'version':'V5.27','scope':'fixed historical feature path and weights; synthetic independent uniform main draws for training and test; reselect all 2978 models and meta rule chronologically for each history; not full synthetic-feature retraining or prospective evidence','input_sha256':{n:sha(n) for n in ['original_v1_run.py','legacy_results.csv','history.csv','result_V5_26.json']},'null_histories':len(records),'null_seeds':null_seeds,'training_rounds':[701,1253],'test_rounds':[1001,1253],'models':len(ids),'actual_primary_reproduction':{'arms':len(labels),'meta_blocks':len(obs_policy),'pass':True},'per_arm_test_tickets_per_history':R*len(eval_seeds)*2*5,'test_model_arm_tickets_all_null_histories':len(records)*len(labels)*R*len(eval_seeds)*2*5,'strategies':out,'best_observed':labels[1+int(np.argmax(dobs))],'max7_paired_delta':{'observed':float(dobs.max()),'null_mean':float(D.max(1).mean()),'null_quantiles':np.quantile(D.max(1),[.025,.5,.975]).tolist(),**tail(D.max(1),dobs.max())},'note':'The observed feature path uses real earlier draws and is held fixed in each synthetic history; conditional simulation cannot supply an unconditional corrected significance test of the actual observed pipeline. Empirical tail limited by 128 trials. Shared portfolios, strategies and rounds within each history not independent. Primary mean only; no rare event inference.','null_records':records,'elapsed_seconds':round(time.monotonic()-started,2),'numpy_version':np.__version__}
(P/'result_V5_27.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'null_metrics.npz',actual_round_means=observed,null_means=M,labels=np.array(labels),seeds=np.array(null_seeds))
print(json.dumps({k:result[k] for k in ['strategies','max7_paired_delta','elapsed_seconds']},indent=2))
