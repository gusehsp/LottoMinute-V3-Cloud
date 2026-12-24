"""V5.32 artificial bias sensitivity study; no claim about real lottery bias.
Five predeclared artificial scenarios, exact oracle comparison, V5.31 blind gate.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,hashlib,sys,time,math
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
assert sha('online_shrinkage_V5_31.py')=='7c211595ed5a9a6cc9a22c46760f6172e602371f26d33b6d188cf09d471ab4f9'
assert sha('result_V5_31.json')=='e08d1f533d39d1825d9c3489a347dda7805803fbc065dbd82ad23c72692eeab6'
source=(P/'online_shrinkage_V5_31.py').read_text().split('t0=time.monotonic()')[0]
ns={'__name__':'v531_engine','__file__':str(P/'online_shrinkage_V5_31.py')}
exec(compile(source,ns['__file__'],'exec'),ns)
run=ns['run'];feat=ns['ns'];D=feat['D'];srcw=feat['srcw']
start=700;end=1254;R=end-start;threshold=20.;logthreshold=math.log(threshold)
scenarios=[('fair','uniform',0.),('triple_2pct','triple',.02),('triple_10pct','triple',.10),('triple_30pct','triple',.30),('movement_30pct','path',.30)]
trials=20
allnums=np.arange(45);allweights=np.ones(625)/625
# All scenarios use independent, explicit simulation seeds; first 700 outcomes fair.
# Artificial bias is active only from round 701. Bonus is always uniform among remaining numbers.
def generate(kind,rho,seed):
 g=np.random.default_rng(seed);h=np.empty((end,7),int)
 core=g.choice(45,3,replace=False) # hidden synthetic-only artificial motif, never a real prediction
 oracle=[]
 for t in range(end):
  anchor=np.array([],int)
  if t>=start and g.random()<rho:
   if kind=='triple':anchor=core
   elif kind=='path':
    n=h[t-1,g.choice(7,p=srcw)];dest=D[g.integers(625),n]
    anchor=np.array([dest if dest<45 else g.integers(45)])
  if len(anchor):
   main=np.sort(np.r_[anchor,g.choice(allnums[~np.isin(allnums,anchor)],6-len(anchor),replace=False)])
  else:main=np.sort(g.choice(45,6,replace=False))
  bonus=g.choice(allnums[~np.isin(allnums,main)])
  h[t]=np.r_[main,bonus]
  if t>=start:
   if kind=='triple':r=1-rho+rho*math.comb(45,3)/math.comb(6,3)*int(np.isin(core,main).all())
   elif kind=='path':
    source=D[:,h[t-1]]
    p=np.bincount(source.ravel(),weights=(allweights[:,None]*srcw).ravel(),minlength=46)
    pp=p[:45]+p[45]/45
    assert np.isclose(pp.sum(),1)
    r=1-rho+rho*45/6*pp[main].sum()
   else:r=1.
   oracle.append(math.log(r))
 assert all(len(set(x))==7 for x in h)
 return h,np.array(oracle)
def wilson(k,n):
 z=1.959963984540054;p=k/n;den=1+z*z/n
 ce=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return [max(0,ce-half),min(1,ce+half)]
def detect(logpath):
 ids=np.flatnonzero(logpath>=logthreshold)
 return int(ids[0]+1) if len(ids) else None
# independently enumerate a tiny exact conditional bias distribution to verify normalization.
tiny=list(__import__('itertools').combinations(range(8),4));motif=[0,1];rho=.3
rr=np.array([1-rho+rho*math.comb(8,2)/math.comb(4,2)*int(set(motif)<=set(x)) for x in tiny])
assert np.isclose(rr.mean(),1) and rr.min()>0
records=[];paths=[];t0=time.monotonic()
for si,(name,kind,rho) in enumerate(scenarios):
 for j in range(trials):
  seed=532000+100*si+j
  h,olog=generate(kind,rho,seed)
  sc,info,_,lp=run(h)
  op=np.cumsum(olog);blind=detect(lp);oracle=detect(op)
  assert (info['first_cross_round'] is None)==(blind is None)
  if blind:assert info['first_cross_round']==start+blind
  if kind=='uniform':assert np.all(op==0)
  rec={'scenario':name,'seed':seed,'blind_crossing_delay':blind,'oracle_crossing_delay':oracle,'blind_max_e':float(math.exp(max(0,lp.max()))),'oracle_max_e':float(math.exp(min(700,max(0,op.max())))),'blind_final_log_e':float(lp[-1]),'oracle_final_log_e':float(op[-1]),'blind_active_test_rounds':info['active_test_rounds'],'blind_grid_eval_log_gain':float(sc[:,4,0].mean()),'gated_eval_log_gain':float(sc[:,6,0].mean()),'uniform_eval_log_gain':0.}
  records.append(rec);paths.append([lp,op])
 print(name,'blind',sum(r['scenario']==name and r['blind_crossing_delay'] is not None for r in records),'oracle',sum(r['scenario']==name and r['oracle_crossing_delay'] is not None for r in records),flush=True)
summary={}
for name,kind,rho in scenarios:
 rs=[r for r in records if r['scenario']==name]
 bd=[r['blind_crossing_delay'] for r in rs if r['blind_crossing_delay'] is not None];od=[r['oracle_crossing_delay'] for r in rs if r['oracle_crossing_delay'] is not None]
 summary[name]={'artificial_bias_type':kind,'artificial_anchor_probability':rho,'histories':len(rs),'blind_detected':len(bd),'blind_detection_rate':len(bd)/trials,'blind_detection_wilson95':wilson(len(bd),trials),'blind_median_delay_conditional_detected':float(np.median(bd)) if bd else None,'oracle_detected':len(od),'oracle_detection_rate':len(od)/trials,'oracle_detection_wilson95':wilson(len(od),trials),'oracle_median_delay_conditional_detected':float(np.median(od)) if od else None,'blind_median_max_e':float(np.median([r['blind_max_e'] for r in rs])),'oracle_median_max_e':float(np.median([r['oracle_max_e'] for r in rs])),'mean_blind_eval_log_gain':float(np.mean([r['blind_grid_eval_log_gain'] for r in rs])),'mean_gated_eval_log_gain':float(np.mean([r['gated_eval_log_gain'] for r in rs])),'total_gate_active_eval_rounds':sum(r['blind_active_test_rounds'] for r in rs)}
result={'version':'V5.32','scope':'entirely artificial draw histories; blind archived V5.31 sequential evidence gate versus known-generator oracle, not evidence of real draw bias','input_sha256':{n:sha(n) for n in ['history_1254.csv','movement625.py','exact_motif_components_V5_30.py','result_V5_30.json','online_shrinkage_V5_31.py','result_V5_31.json']},'trials_per_scenario':trials,'scenarios':len(scenarios),'full_synthetic_histories':len(records),'synthetic_draws':len(records)*end,'change_round':start+1,'post_change_rounds':R,'threshold_e':threshold,'summary':summary,'normalization_check_pass':True,'oracle_note':'Oracle knows artificial generator and strength (and fixed motif identity); not available for real draws and not a feasible predictive benchmark. Conditional delay is among detections only, censored histories are not assigned a delay. Wilson intervals descriptive for 20 independent histories per scenario.','records':records,'elapsed_seconds':round(time.monotonic()-t0,2),'numpy_version':np.__version__}
(P/'result_V5_32.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'evidence_paths_V5_32.npz',log_e_paths=np.asarray(paths),scenarios=np.array([r['scenario'] for r in records]),seeds=np.array([r['seed'] for r in records]))
print(json.dumps(summary,indent=2),flush=True)
