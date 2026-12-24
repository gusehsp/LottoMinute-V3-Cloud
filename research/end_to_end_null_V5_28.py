"""V5.28 recompute V1 features and chronological model selection on each fair history.
Fixed evenly-spaced 256 of the 2978 archived coefficient vectors (no score selection).
Not coefficient-fitting or an independent future evaluation.
Run: python end_to_end_null_V5_28.py [input_dir]
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import ast,csv,json,hashlib,time,sys,math
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
prior=json.loads((P/'summary_V5_27.json').read_text())
for n in ('original_v1_run.py','history.csv','legacy_results.csv'):assert sha(n)==prior['input_sha256'][n]
tree=ast.parse((P/'original_v1_run.py').read_text())
fun=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('load','features')]
exec(compile(ast.Module(body=fun,type_ignores=[]),'archived_functions','exec'))
actual=load()
with (P/'legacy_results.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
full_ids=np.array([int(r['version']) for r in rows]);assert np.array_equal(full_ids,np.arange(10020001,10022979))
bank=np.linspace(0,len(rows)-1,256,dtype=int);assert len(np.unique(bank))==256
ids=full_ids[bank]
m=np.vstack([np.zeros(10),np.array([json.loads(rows[j]['weights']) for j in bank])])
train_seeds=[52801,52802];eval_seeds=[52811,52812,52813,52814]
null_seeds=list(range(528001,528049))
first=700;preq=940;test=1000;end=1253;R=end-test;N=end-first
windows=(60,120,240);labels=['uniform','W60_K1','W60_K40','W120_K1','W120_K40','W240_K1','W240_K40','nested_adaptive']
metric_names=['ticket_mean','portfolio_max','four_plus','five_plus','second_plus']
started=time.monotonic()
# Algebraically identical V1 feature construction, with cumulative transition and pair
# counts updated incrementally; all statistics for t use only rows preceding t.
def fast_features(a):
 z=np.eye(45)[a[:,1:7]-1].sum(1);b=a[:,7]-1;i=np.arange(45)
 d=np.maximum(abs(i[:,None]%7-i%7),abs(i[:,None]//7-i//7));adj=d==1;adj2=d==2
 def std(v):return (v-v.mean())/(v.std()+1e-9)
 trans=z[:99].T@z[1:100];count=z[:99].sum(0);pair=z[:100].T@z[:100]
 F=[]
 for t in range(100,len(a)):
  h=z[t-100:t];prev=z[t-1];f=h.mean(0);tr=(trans+1)/(count[:,None]+7.5)
  p=pair.copy();np.fill_diagonal(p,0)
  near=np.argsort(h[:-1]@prev)[-10:];nxt=t-100+near+1
  F.append(np.stack([std(f@adj),std(-prev@adj),std(np.bincount(b[t-100:t],minlength=45)),std(z[t-30:t].mean(0)),std(prev@tr),std(z[nxt].mean(0)),std(p@prev),std(prev[::-1]),std(prev@adj2),std(z[t-10:t].mean(0)-f)]))
  trans+=np.outer(z[t-1],z[t]);count+=z[t-1]
  pair+=np.outer(z[t],z[t])-np.outer(z[t-100],z[t-100])
 return z,b,np.array(F)
def synth(seed):
 g=np.random.default_rng(seed)
 nums=np.argsort(g.random((end,45)),axis=1)[:,:7]+1
 main=np.sort(nums[:,:6],axis=1)
 a=np.column_stack([np.arange(1,end+1),main,nums[:,6]])
 assert np.all(np.diff(np.sort(a[:,1:],axis=1),axis=1)>0)
 return a
# Compare full feature matrices with archived source on actual and first synthetic history.
feature_checks=[]
for name,h in [('actual',actual),('synthetic',synth(null_seeds[0]))]:
 old=features(h);new=fast_features(h)
 for x,y in zip(old,new):np.testing.assert_array_equal(x,y)
 feature_checks.append({'history':name,'feature_rows':len(old[2]),'values':old[2].size,'all_exact':True})
# Mutate all outcomes from each target onward: target feature must not change.
z,b,F=fast_features(actual)
cuts=[700,940,1000,1100,1252]
for t in cuts:
 h=actual.copy();h[t:,1:]=((h[t:,1:]+7)%45)+1
 _,_,alt=fast_features(h)
 np.testing.assert_array_equal(F[t-100],alt[t-100])
print('feature equivalence and target-causality checks passed',flush=True)
def ticket_idx(bias,seed,t,rep):
 g=np.random.default_rng(np.random.SeedSequence([seed,t,rep]))
 return np.argsort(bias+g.gumbel(size=45),axis=1)[:,-30:][:,g.permutation(30)].reshape(-1,5,6)
def evaluate_history(a,save_log=False):
 z,b,F=fast_features(a)
 scores=np.zeros((N,len(m)))
 for t in range(first,end):
  bias=m@F[t-100]
  for seed in train_seeds:
   for rep in (0,1):
    idx=ticket_idx(bias,seed,t,rep)
    scores[t-first]+=z[t][idx].sum(-1).mean(1)/(len(train_seeds)*2)
 prefix=np.vstack([np.zeros((1,len(m))),np.cumsum(scores,axis=0)])
 past=np.zeros((end-preq,6));meta_log=[];q=0;out=np.zeros((R,8,5));checks=0
 for t in range(preq,end):
  sels=[]
  for w in windows:
   v=(prefix[t-first]-prefix[t-first-w])[1:]/w
   rank=np.lexsort((ids,-v))[:40]+1
   sels.extend([rank[:1],rank])
  if t>=test:
   if (t-test)%20==0:
    q=int(np.argmax(past[t-preq-60:t-preq].mean(0)));meta_log.append(labels[q+1])
   bias=m@F[t-100]
   for seed in eval_seeds:
    for rep in (0,1):
     u=np.random.default_rng(np.random.SeedSequence([52899,seed,t,rep])).random()
     selected=[0]+[int(sel[min(int(u*len(sel)),len(sel)-1)]) for sel in sels]
     selected.append(selected[q+1])
     idx=ticket_idx(bias[selected],seed,t,rep)
     h=z[t][idx].sum(-1);win=(h==6)|((h==5)&(idx==b[t]).any(-1))
     out[t-test]+=np.stack([h.mean(1),h.max(1),(h>=4).sum(1),(h>=5).sum(1),win.sum(1)],1)/(len(eval_seeds)*2)
     if save_log:
      assert np.all(np.diff(np.sort(idx.reshape(8,30),axis=1),axis=1)>0);checks+=8
  for j,sel in enumerate(sels):past[t-preq,j]=scores[t-first,sel].mean()
 return out,meta_log,checks
obs,obsmeta,checks=evaluate_history(actual,True)
print('actual reduced-bank evaluation complete, mean',obs.mean(0)[:,0].tolist(),flush=True)
null=[];meta=[]
for i,seed in enumerate(null_seeds):
 arr,pol,_=evaluate_history(synth(seed));null.append(arr.mean(0));meta.append(pol)
 if (i+1)%8==0:print('synthetic full histories',i+1,'/',len(null_seeds),flush=True)
M=np.stack(null);O=obs.mean(0);D=M[:,1:,0]-M[:,0,None,0];dobs=O[1:,0]-O[0,0];portfolio_count=R*len(eval_seeds)*2
def tail(v,x):return {'exceedances':int((v>=x).sum()),'plus_one_tail':float((1+(v>=x).sum())/(len(v)+1))}
summary={}
for j,name in enumerate(labels):
 v=M[:,j,0];d={'actual_mean':float(O[j,0]),'null_mean':float(v.mean()),'null_quantiles':np.quantile(v,[.025,.5,.975]).tolist(),'actual_portfolio_max':float(O[j,1]),'actual_four_plus':int(round(O[j,2]*portfolio_count)),'actual_five_plus':int(round(O[j,3]*portfolio_count)),'actual_second_plus':int(round(O[j,4]*portfolio_count)),'null_four_plus':int(round(M[:,j,2].sum()*portfolio_count)),'null_five_plus':int(round(M[:,j,3].sum()*portfolio_count)),'null_second_plus':int(round(M[:,j,4].sum()*portfolio_count)),'absolute_tail':tail(v,O[j,0])}
 if j:d.update(actual_paired_delta=float(dobs[j-1]),paired_tail=tail(D[:,j-1],dobs[j-1]),max7_tail=tail(D.max(1),dobs[j-1]))
 summary[name]=d
per_arm=portfolio_count*5
result={'version':'V5.28','scope':'full synthetic draw path including bonus, feature recomputation and chronological model reselection; fixed archived coefficient subset, no new weight fitting; actual historical comparator reused and retrospective','input_sha256':{n:sha(n) for n in ['original_v1_run.py','history.csv','legacy_results.csv','summary_V5_27.json']},'bank_rule':'256 indices evenly spaced by version order, no outcomes used, unchanged coefficients','models':len(ids),'model_versions':ids.tolist(),'training_seeds':train_seeds,'evaluation_seeds':eval_seeds,'null_seeds':null_seeds,'null_histories':len(null_seeds),'synthetic_draws_per_history':end,'total_synthetic_draws':end*len(null_seeds),'eval_rounds':[1001,1253],'per_arm_test_tickets':per_arm,'total_null_test_tickets':per_arm*len(labels)*len(null_seeds),'actual_test_tickets_all_arms':per_arm*len(labels),'feature_equivalence':feature_checks,'feature_causality_checks':{'target_rounds':[t+1 for t in cuts],'all_exact':True},'nonoverlap_portfolios_checked_actual':checks,'model_selection':'prior windows 60/120/240, top 1/40, one selected model per 5-ticket portfolio; 20-round meta update using 60 previous prequential scores; separate training/eval RNG streams','actual_meta_rules':obsmeta,'null_meta_rules':meta,'summary':summary,'best_actual_rule':labels[1+np.argmax(dobs)],'max7':{'actual_max_delta':float(dobs.max()),'null_mean_max_delta':float(D.max(1).mean()),'null_quantiles':np.quantile(D.max(1),[.025,.5,.975]).tolist(),**tail(D.max(1),dobs.max())},'exact_single_ticket_mean':.8,'expected_null_second_plus_per_arm':per_arm*len(null_seeds)*7/math.comb(45,6),'limitations':'Reduced model bank and fewer streams than V5.26/V5.27; not a direct full-bank replication. 48 null draws histories limit tail precision. Archived weights are fixed, not retrained; actual history reused, so empirical tails are exploratory, not independent predictive evidence.','elapsed_seconds':round(time.monotonic()-started,2),'numpy_version':np.__version__}
(P/'result_V5_28.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'null_full_metrics.npz',null_means=M,actual_round_metrics=obs,labels=np.array(labels),metric_names=np.array(metric_names),null_seeds=np.array(null_seeds))
print(json.dumps({k:result[k] for k in ['summary','max7','elapsed_seconds']},indent=2))
