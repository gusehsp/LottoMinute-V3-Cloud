"""Equal-exposure uniform reference for V5.25, disjoint 5x6 tickets per portfolio.
Simulate ordered positions of six winning numbers and one bonus uniformly without
replacement among 45 positions; first 30 positions form disjoint tickets.
Actual drawn numbers are irrelevant for a uniform reference.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,math,sys,hashlib,time
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.')
source=P/'result_V5_25.json'
r=json.loads(source.read_text())
n=2978*253*2
assert all(x['groups']['all_models']['test_tickets']==n*5 for x in r['per_seed'])
t0=time.monotonic();results=[]
for seed in r['seeds']:
 rng=np.random.default_rng(np.random.SeedSequence([52599,seed]))
 totals=np.zeros(6,dtype=np.int64)
 for start in range(0,n,100000):
  size=min(100000,n-start)
  pos=np.empty((size,7),np.int8)
  for j in range(7):
   k=rng.integers(0,45,size=size,dtype=np.int8)
   if j:
    bad=(k[:,None]==pos[:,:j]).any(1)
    while bad.any():
     k[bad]=rng.integers(0,45,size=int(bad.sum()),dtype=np.int8)
     bad=(k[:,None]==pos[:,:j]).any(1)
   pos[:,j]=k
  assert not (np.diff(np.sort(pos,axis=1),axis=1)==0).any()
  h=(pos[:,:6,None]//6==np.arange(5)).sum(1)
  bonus=pos[:,6,None]//6==np.arange(5)
  totals+=np.array([h.sum(),h.max(1).sum(),(h>=4).sum(),(h>=5).sum(),(h==6).sum(),((h==5)&bonus).sum()])
 results.append({'seed':seed,'portfolios':n,'tickets':n*5,**dict(zip(['matches','portfolio_max_sum','four_plus','five_plus','first','second'],map(int,totals)))})
 print(seed,results[-1]['first']+results[-1]['second'],flush=True)
keys=['portfolios','tickets','matches','portfolio_max_sum','four_plus','five_plus','first','second']
tot={k:sum(x[k] for x in results) for k in keys}
tot['second_plus']=tot['first']+tot['second'];tot['ticket_mean']=tot['matches']/tot['tickets'];tot['portfolio_max']=tot['portfolio_max_sum']/tot['portfolios']
# Compare exact exposure, and recover model aggregate from per-seed averages.
model={}
for k in ('four_plus','five_plus'):
 model[k]=round(sum(x['groups']['all_models']['metrics'][k]*n for x in r['per_seed']))
model['ticket_mean']=sum(x['groups']['all_models']['metrics']['ticket_mean'] for x in r['per_seed'])/len(results)
model['portfolio_max']=sum(x['groups']['all_models']['metrics']['portfolio_max'] for x in r['per_seed'])/len(results)
model.update(first=r['rank_counts']['1'],second=r['rank_counts']['2'],second_plus=r['groups']['all_models']['observed_second_plus'],tickets=r['groups']['all_models']['test_tickets'])
assert model['tickets']==tot['tickets']
N=tot['tickets'];C=math.comb(45,6)
exp={'four_plus':N*sum(math.comb(6,k)*math.comb(39,6-k) for k in (4,5,6))/C,'five_plus':N*(6*39+1)/C,'first':N/C,'second':6*N/C,'second_plus':7*N/C}
out={'version':'V5.25','method':'independent uniform portfolios of five disjoint tickets; exact ordered-position sampling','input_result_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'model':model,'uniform':tot,'exact_uniform_expectations':exp,'per_seed':results,'scope':'Descriptive equal-exposure comparison; model portfolios share RNG/history unlike independently simulated uniform portfolios; no iid p-value for model pool.','elapsed_seconds':round(time.monotonic()-t0,2)}
(P/'equal_exposure_V5_25.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
