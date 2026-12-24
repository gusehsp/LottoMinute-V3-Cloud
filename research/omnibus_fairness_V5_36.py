"""V5.36 descriptive omnibus history audit, joint fair-draw Monte Carlo correction.
No predictions, no real bias inference from repeated exploratory history.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import csv,itertools,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def sha(n):return hashlib.sha256((P/n).read_bytes()).hexdigest()
assert sha('history_1254.csv')=='d147ca0a56c6d01b12537c554696929038c1fb6134f00a05a3fa4ca93fa53948'
assert sha('result_V5_35.json')=='3bb83a76b8f25228865fd253577f9929e65e5cc0d61a5a585be3cb6909576409'
N=45;K=6;L=1254;null_trials=1024
with (P/'history_1254.csv').open(encoding='utf-8-sig') as f:
 a=np.array(sorted([[int(r[0].replace(',',''))]+[int(x) for x in r[1:8]] for r in list(csv.reader(f))[1:] if r]))
assert np.array_equal(a[:,0],np.arange(1,L+1));real=a[:,1:]-1
assert np.all(np.diff(np.sort(real,axis=1),axis=1)>0)
names=['main_frequency_dispersion','bonus_frequency_dispersion','pair_collision','pair_max','triple_collision','triple_max','quad_collision','quad_max','main_lag1_transition_dispersion','bonus_lag1_transition_dispersion','same_draw_bonus_main_dispersion','consecutive_overlap_distribution','geometry_distance_distribution','main_frequency_change_scan','bonus_frequency_change_scan']
ix={k:np.array(list(itertools.combinations(range(6),k))) for k in (2,3,4)}
rank=np.array([[math.comb(n,j) if n>=j else 0 for n in range(N)] for j in range(5)])
xy=np.stack([np.arange(N)//7,np.arange(N)%7],1);dist=((xy[:,None]-xy[None,:])**2).sum(2)
pairdist=np.bincount(dist[np.triu_indices(N,1)]);distmask=pairdist>0
shape_expected=L*math.comb(6,2)*pairdist[distmask]/math.comb(N,2)
overlap_expected=(L-1)*np.array([math.comb(6,k)*math.comb(39,6-k)/math.comb(45,6) for k in range(7)])
assert np.isclose(overlap_expected.sum(),L-1)
splits=(200,400,600,800,1000)
eye=np.eye(N);offdiag=~np.eye(N,dtype=bool)
def chisq(obs,expected):return float(np.sum(np.square(obs-expected)/expected))
def stats(h):
 main=np.sort(h[:,:6],axis=1);bonus=h[:,6]
 z=eye[main].sum(1);b=eye[bonus];tot=z.sum(0);bt=b.sum(0)
 res=[chisq(tot,L*K/N),chisq(bt,L/N)]
 for k in (2,3,4):
  v=main[:,ix[k]]
  cid=rank[np.arange(1,k+1),v].sum(-1)
  counts=np.bincount(cid.ravel(),minlength=math.comb(N,k))
  assert counts.sum()==L*math.comb(6,k)
  res += [float(np.sum(counts*(counts-1)//2)),float(counts.max())]
 res += [chisq(z[:-1].T@z[1:],(L-1)*(K/N)**2),chisq(b[:-1].T@z[1:],(L-1)*K/N**2)]
 co=b.T@z;assert np.all(np.diag(co)==0)
 res.append(chisq(co[offdiag],L*K/(N*(N-1))))
 ov=np.bincount((z[:-1]*z[1:]).sum(1).astype(int),minlength=7)
 res.append(chisq(ov,overlap_expected))
 pd=np.bincount(dist[main[:,ix[2][:,0]],main[:,ix[2][:,1]]].ravel(),minlength=len(pairdist))
 res.append(chisq(pd[distmask],shape_expected))
 # Maximum of five predetermined split statistics, internally calibrated under null.
 for x,p in [(z,K/N),(b,1/N)]:
  c=np.cumsum(x,axis=0);allcount=c[-1]
  res.append(max(float(np.square(c[t-1]-t/L*allcount).sum()/(t*(1-t/L)*p*(1-p))) for t in splits))
 assert len(res)==len(names) and np.isfinite(res).all()
 return np.array(res)
# Independent full fair histories: choose seven distinct labels uniformly, last bonus.
def draw(seed):
 g=np.random.default_rng(seed);v=np.argsort(g.random((L,N)),axis=1)[:,:7];return v
# Prespecified artificial positive controls; not real draw assumptions.
# Replace a fraction of outcomes with an unknown fixed anchor, uniformly complete remaining.
def positive(seed,k,rho):
 g=np.random.default_rng(seed);core=g.choice(N,k,replace=False);order=np.argsort(g.random((L,N)),axis=1);h=order[:,:7].copy()
 for t in np.flatnonzero(g.random(L)<rho):
  r=order[t][~np.isin(order[t],core)];h[t,:6]=np.r_[core,r[:6-k]];h[t,6]=r[6-k]
 return h
# Full rank-based multiplicity calibration, exchangeable under fair specified null.
# Each row gets inclusive upper-tail ranks across same data matrix; min rank statistic
# across 15 prespecified tests accounts for dependence. No independence assumption.
def calibrate(obs,null):
 X=np.vstack([obs,null]);n=len(X)
 raw=rankdata(-X,axis=0,method='max')/n
 mins=raw.min(1);global_p=float(np.count_nonzero(mins<=mins[0])/n)
 adj=np.array([np.count_nonzero(mins<=x)/n for x in raw[0]])
 assert np.all(adj>=raw[0]-1e-12) and global_p==float(adj.min())
 return raw[0],adj,global_p
# Small exchangeability/tie check: all statistics tied gives p=1 exactly.
p,q,g=calibrate(np.ones(2),np.ones((10,2)));assert np.array_equal(p,[1,1]) and np.array_equal(q,[1,1]) and g==1
t0=time.monotonic();obs=stats(real);null=[]
for i in range(null_trials):
 null.append(stats(draw(536000+i)))
 if (i+1)%256==0:print('fair histories',i+1,'/',null_trials,flush=True)
null=np.stack(null)
raw,adj,global_p=calibrate(obs,null)
print('omnibus global tail',global_p,'minimum raw',raw.min(),flush=True)
# Positive controls on new independent artificial histories, conditional reference calibration.
positive_records=[]
for kind,k,rho in [('main_anchor_20pct',1,.20),('triple_anchor_2pct',3,.02),('quad_anchor_2pct',4,.02)]:
 for j in range(24):
  seed=537100+len(positive_records)
  s=stats(positive(seed,k,rho));r,p,g=calibrate(s,null)
  positive_records.append({'condition':kind,'seed':seed,'global_p':g,'most_extreme_statistic':names[int(r.argmin())]})
 print(kind,sum(x['condition']==kind and x['global_p']<=.05 for x in positive_records),'/',24,flush=True)
summary={}
for j,name in enumerate(names):
 summary[name]={'observed':float(obs[j]),'null_mean':float(null[:,j].mean()),'null_quantiles':np.quantile(null[:,j],[.025,.5,.975]).tolist(),'raw_monte_carlo_p':float(raw[j]),'familywise_adjusted_p':float(adj[j])}
pos_summary={n:{'detected':sum(r['condition']==n and r['global_p']<=.05 for r in positive_records),'histories':24} for n in ('main_anchor_20pct','triple_anchor_2pct','quad_anchor_2pct')}
result={'version':'V5.36','scope':'descriptive omnibus fair-draw history audit; historical records repeatedly explored, so no independent evidence or real draw bias conclusion','input_sha256':{n:sha(n) for n in ['history_1254.csv','result_V5_35.json']},'history_rounds':[1,L],'prespecified_statistics':names,'null_histories':len(null),'null_draws':len(null)*L,'null_seeds':[536000,536000+null_trials-1],'calibration':'inclusive rank-based joint min-p across all 15 stats incl observed and null; preserves common-draw dependencies under fair-draw exchangeability. Does not correct prior research-wide selection.','global_p':global_p,'min_raw_p':float(raw.min()),'most_extreme':names[int(raw.argmin())],'summary':summary,'positive_controls':pos_summary,'positive_control_records':positive_records,'positive_control_draws':len(positive_records)*L,'limits':'Retrospective diagnostics chosen after prior research, not independent confirmation. Finite 1024 null histories; one-sided upper tails for dispersion and collision metrics; no claim actual draw manipulation, fair distribution not proved by non-rejection. No prospective picks.','elapsed_seconds':round(time.monotonic()-t0,2)}
(P/'result_V5_36.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(P/'null_stats_V5_36.npz',observed_stats=obs,null_stats=null,stat_names=np.array(names),null_seeds=np.arange(536000,536000+null_trials))
print(json.dumps({'global_p':global_p,'summary':summary,'positive_controls':pos_summary,'elapsed_seconds':result['elapsed_seconds']},indent=2))
