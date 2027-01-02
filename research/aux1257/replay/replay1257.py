import csv,hashlib,random,json,math,itertools,collections
from pathlib import Path
import numpy as np
from scipy.stats import binom
from v517_register_1256 import portfolio,weights,validate_registration
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
reg=json.loads(Path('round_1257.json').read_text())
validate_registration(reg)
assert sha('round_1257.json')=='0c282c01a0519256b72aee275e00d610a1e97842289b25d094c52fc6cfa55fbb'
D={}
for f in ['history_1254.csv','verified_draw_1255.csv','verified_draw_1256.csv']:
 assert sha(f)==reg['source_sha256'][f]
 for row in list(csv.reader(open(f,encoding='utf-8-sig')))[1:]:
  if row:D[int(row[0].replace(',',''))]=tuple(map(int,row[-7:]))
assert sorted(D)==list(range(1,1257))
T=np.array([list(map(int,r[-6:])) for r in list(csv.reader(open('lotto_1257_10sets_v2.csv',encoding='utf-8-sig')))[1:]])-1
assert (T[:5]+1).tolist()==reg['research']
first=T[:5].flatten();rest=np.setdiff1d(np.arange(45),first)
freq=np.bincount(T.flatten(),minlength=45)
assert sorted(freq)==[1]*30+[2]*15
double=np.where(freq==2)[0];single=np.where(freq==1)[0]
assert max(len(set(u)&set(v)) for u,v in itertools.combinations(T,2))==1
A=np.zeros((45,45),int)
for i,j in itertools.product(range(45),repeat=2):
 a,c=divmod(i,7);d,e=divmod(j,7);A[i,j]=abs(a-d)+abs(c-e)<=1
K=np.linalg.matrix_power(A,5)
seeds=[125701,125702,125703,125704]
methods=['repeat','grid','uniform']
def make(past,seed):
 # Input contains completed draws only.
 main=[tuple(x-1 for x in row[:6]) for row in past]
 w=weights(main)['repeat_transition']
 rng=np.random.default_rng([seed,len(past)])
 labels=np.arange(45)
 labels[first]=np.array(portfolio(w,seed*10000+len(past))).flatten()-1
 labels[rest]=rng.permutation(np.setdiff1d(np.arange(45),labels[first]))
 score=17*K[list(main[-1])].sum(0)+18*K[past[-1][-1]-1]
 order=np.lexsort((rng.random(45),-score))
 grid=np.arange(45);grid[double]=rng.permutation(order[:15]);grid[single]=rng.permutation(order[15:])
 return np.stack([labels[T],grid[T],rng.permutation(45)[T]])
history=list(map(D.get,range(1,1257)))
picks=np.empty((556,4,3,10,6),int)
for i in range(700,1256):
 for j,seed in enumerate(seeds):picks[i-700,j]=make(history[:i],seed)
for i in [700,912,1143,1255]:
 alt=history[:i]+[tuple(range(1,8))]
 np.testing.assert_array_equal(make(alt[:-1],seeds[0]),picks[i-700,0])
Y=np.eye(45,dtype=np.int8)[np.array(history[700:])-1]
idx=np.arange(556)[:,None,None,None,None]
h=Y[:,:6].sum(1)[idx,picks].sum(-1);b=Y[:,6][idx,picks].sum(-1)
mx=h.max(-1);assert np.all(mx>=1)
N=math.comb(45,6);p=np.array([1875065,113500,2350,60])/N
obs=np.stack([mx>=3,mx>=4,mx>=5,((h==5)&(b==1)).any(3)],axis=3)
summary=dict(scope='reused 701-1256 V2 incidence structure only',seeds=seeds,expected=(556*p).tolist(),null95=np.array(binom.interval(.95,556,p)).tolist(),methods={})
for j,name in enumerate(methods):
 count=obs[:,:,j].sum(0)
 delta=obs[:,:,j].mean(1)-obs[:,:,2].mean(1)
 # Resample complete paired round vectors in blocks to preserve common draws across seeds.
 rng=np.random.default_rng(125700+j)
 blocks=delta.reshape(139,4,4).sum(1)
 ci=np.percentile(blocks[rng.integers(139,size=(10000,139))].sum(1),[2.5,97.5],axis=0)
 summary['methods'][name]=dict(counts=count.tolist(),average=count.mean(0).tolist(),paired_difference=delta.sum(0).tolist(),paired_block95=ci.tolist(),primary_seed_p=binom.sf(count[0]-1,556,p).tolist(),mean_hits=float(h[:,:,j].mean()))
print(summary)
with open('replay.csv','w') as f:
 wr=csv.writer(f);wr.writerow(['round','seed','method','tickets','hits','bonus','max'])
 for i,j,k in itertools.product(range(556),range(4),range(3)):
  wr.writerow([701+i,seeds[j],methods[k],(picks[i,j,k]+1).tolist(),h[i,j,k].tolist(),b[i,j,k].tolist(),mx[i,j,k]])
summary['sha256']={str(f):sha(f) for f in [*Path('.').glob('*.csv'),*Path('.').glob('*.py'),Path('round_1257.json')]}
Path('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
