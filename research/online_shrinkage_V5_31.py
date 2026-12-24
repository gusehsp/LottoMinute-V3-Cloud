"""V5.31 prior-only exact probability mass shrinkage and evidence gate.
Loads the verified V5.30 feature definitions only; never generates future tickets.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,hashlib,sys,time,math
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
assert sha('exact_motif_components_V5_30.py')=='ad42af099901817a01c18e0a69619e24300b13679998ce97a039ab748ba3ca5e'
assert sha('result_V5_30.json')=='1b318c5a982d904d5f1564fd3b6d3f350a6c4750dd90f4815d2dcaab5a6bec9a'
# Load only archived declarations up to the explicit test/execution boundary.
source=(P/'exact_motif_components_V5_30.py').read_text().split('# Exhaustive normalization plus marginals')[0]
ns={'__name__':'v530_feature_definitions','__file__':str(P/'exact_motif_components_V5_30.py')}
exec(compile(source,ns['__file__'],'exec'),ns)
a=ns['a'];prep=ns['prep'];probabilities=ns['probabilities'];ratio=ns['ratio'];anchor_prob=ns['anchor_prob']
start=700;test=900;end=1254;R=end-test
masses=np.array([.001,.005,.01,.025,.05,.10])
# Uniform has 50% prior. Other 30 experts each have 1/60.
expert_mass=np.r_[0,np.tile(masses,5)]
expert_component=np.r_[-1,np.repeat(np.arange(5),len(masses))]
prior=np.r_[.5,np.full(30,.5/30)]
assert np.isclose(prior.sum(),1)
old_prior=np.ones(6)/6
threshold=20.;logthreshold=math.log(threshold)
names=['uniform','fixed_1pct','fixed_5pct','v530_online_5pct','bayes_grid','shrink_quarter','evidence_gate']
seeds=list(range(531001,531033))
uni=np.ones(45)*6/45
def features_for_round(h,t,sh,roll):
 pools=probabilities(h,t,sh,roll)
 anch=np.stack([anchor_prob(m,w) for m,w in pools])
 r=np.array([ratio(h[t,:6],m,w) for m,w in pools])
 y=np.zeros(45);y[h[t,:6]]=1
 return r,anch,y
def predict(r,anch,w,oldw,logwealth):
 gridr=np.r_[1,1+expert_mass[1:]*(r[expert_component[1:]]-1)]
 gridm=np.vstack([uni,uni+expert_mass[1:,None]*(anch[expert_component[1:]]-uni)])
 oldr=np.r_[1,1+.05*(r-1)];oldm=np.vstack([uni,uni+.05*(anch-uni)])
 bayes_r=float(w@gridr);bayes_m=w@gridm
 active=logwealth>=logthreshold
 rr=np.array([1,1+.01*(r.mean()-1),1+.05*(r.mean()-1),oldw@oldr,bayes_r,1+.25*(bayes_r-1),bayes_r if active else 1])
 mm=np.stack([uni,uni+.01*(anch.mean(0)-uni),uni+.05*(anch.mean(0)-uni),oldw@oldm,bayes_m,uni+.25*(bayes_m-uni),bayes_m if active else uni])
 assert np.all(rr>=.9-1e-12) and np.allclose(mm.sum(1),6) and np.all(mm>=0) and np.all(mm<=1)
 return rr,mm,gridr,oldr,active
def run(h,record=False):
 sh,roll=prep(h);w=prior.copy();oldw=old_prior.copy();wealth=0.;maxwealth=0.;first_cross=None
 active_count=0;weights=[];history=[];logpath=[]
 for t in range(start,end):
  r,anch,y=features_for_round(h,t,sh,roll)
  rr,mm,gr,orr,active=predict(r,anch,w,oldw,wealth)
  if t>=test:
   history.append(np.stack([np.log(rr),np.mean((mm-y)**2,axis=1),mm@y],axis=1))
   active_count+=int(active)
   if record:weights.append([float(w[0]),float(w@expert_mass),wealth,int(active)])
  wealth+=math.log(rr[4]);maxwealth=max(maxwealth,wealth)
  if wealth>=logthreshold and first_cross is None:first_cross=t+1
  logpath.append(wealth)
  w*=gr;w/=w.sum()
  oldw*=orr;oldw/=oldw.sum()
  # Independent recombination check: wealth update is prior mixture ratio.
  assert abs(w.sum()-1)<1e-10
 return np.array(history),{'final_logwealth':wealth,'max_logwealth':maxwealth,'first_cross_round':first_cross,'active_test_rounds':active_count,'final_uniform_weight':float(w[0]),'final_expected_anchor_mass':float(w@expert_mass),'final_weights':w.tolist()},np.array(weights),np.array(logpath)
def synth(seed):
 g=np.random.default_rng(seed);v=np.argsort(g.random((end,45)),axis=1)[:,:7]
 return np.column_stack([np.sort(v[:,:6],axis=1),v[:,6]])
t0=time.monotonic()
obs,aux,wlog,lpath=run(a,True)
p=json.loads((P/'result_V5_30.json').read_text())
for i,k in [(0,'uniform'),(3,'online_mixture')]:
 np.testing.assert_allclose(obs.mean(0)[i],[p['summary'][k]['mean_log_gain'],p['summary'][k]['brier'],p['summary'][k]['exact_expected_matches_on_outcomes']],rtol=0,atol=1e-12)
print('V5.30 uniform and online all 6 primary metrics reproduced',flush=True)
# Causal gate check: mutate outcome and future history; prior posterior weight
# and forecast marginals for target itself are independent of mutated suffix.
cuts=[900,1000,1100,1253]
for t in cuts:
 alt=a.copy();alt[t:]=(alt[t:]+13)%45
 alt_obs,alt_aux,alt_w,alt_l=run(alt,True)
 np.testing.assert_array_equal(wlog[:t-test+1],alt_w[:t-test+1])
 np.testing.assert_array_equal(obs[:t-test],alt_obs[:t-test])
 print('causality',t+1,flush=True)
null=[];nullmeta=[]
for i,s in enumerate(seeds):
 sc,me,*_=run(synth(s));null.append(sc.mean(0));nullmeta.append({'seed':s,**me})
 if (i+1)%8==0:print('synthetic',i+1,'/',len(seeds),flush=True)
N=np.stack(null);O=obs.mean(0);rng=np.random.default_rng(53190)
bi=((rng.integers(R,size=(5000,math.ceil(R/20),1))+np.arange(20))%R).reshape(5000,-1)[:,:R]
summary={}
for j,n in enumerate(names):
 q=obs[:,j,0][bi].mean(1)
 summary[n]={'historical_mean_log_gain':float(O[j,0]),'historical_brier':float(O[j,1]),'historical_expected_matches_on_outcomes':float(O[j,2]),'historical_log_bonferroni_interval':np.quantile(q,[.05/12,1-.05/12]).tolist(),'synthetic_mean_log_gain':float(N[:,j,0].mean()),'synthetic_mean_brier':float(N[:,j,1].mean()),'synthetic_log_quantiles':np.quantile(N[:,j,0],[.025,.5,.975]).tolist()}
crosses=sum(x['first_cross_round'] is not None for x in nullmeta)
result={'version':'V5.31','scope':'retrospective and synthetic fair-draw exact scoring; 31 fixed mass experts and prior-only online posterior; not independent future evidence','input_sha256':{n:sha(n) for n in ['history_1254.csv','movement625.py','exact_motif_components_V5_30.py','result_V5_30.json']},'training_rounds':[701,900],'evaluation_rounds':[901,1254],'experts':31,'mass_grid':masses.tolist(),'uniform_prior':.5,'threshold_e_value':threshold,'exact_null_bound':'If fair independent main draws, fixed before observing outcomes, normalized predictive likelihood ratios form a nonnegative martingale. Probability of ever reaching wealth >=20 is <=0.05; retrospective use does not establish a real-world significance claim.',
 'historical':aux,'summary':summary,'synthetic_histories':len(seeds),'synthetic_draws':len(seeds)*end,'synthetic_seeds':seeds,'synthetic_crossing_histories':crosses,'synthetic_active_test_rounds':sum(x['active_test_rounds'] for x in nullmeta),'synthetic_meta':nullmeta,'causality_targets':[t+1 for t in cuts],'prior_metrics_reproduced':True,
 'limitations':'32 synthetic histories have coarse crossing-frequency precision; archived historical reuse and strategy-development multiplicity preclude independent inference; evidence gate deliberately outputs uniform absent sufficient evidence, not a probability improvement. No new prospective tickets.','elapsed_seconds':round(time.monotonic()-t0,2)}
(P/'result_V5_31.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'score_arrays_V5_31.npz',historical_round_scores=obs,synthetic_mean_scores=N,expert_mass=expert_mass,weight_log=wlog,wealth_log=lpath,strategies=np.array(names))
print(json.dumps({k:result[k] for k in ['summary','historical','synthetic_crossing_histories','synthetic_active_test_rounds','elapsed_seconds']},indent=2))
