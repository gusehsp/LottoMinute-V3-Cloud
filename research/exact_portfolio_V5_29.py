"""Exact fair lottery portfolio coverage audit; abstract label sets, not predictions.
Every main combination is enumerated; 2nd+ union counted by seven-number draw sets.
"""
import csv,itertools,math,json,hashlib,time,sys
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
prior=json.loads((P/'result_V5_28.json').read_text())
assert prior['version']=='V5.28'
N=45;C6=math.comb(N,6);C7=math.comb(N,7)
bit=np.left_shift(np.uint64(1),np.arange(N,dtype=np.uint64))
# Abstract label families. Each has five distinct six-label tickets.
# All have identical single-ticket probabilities; only portfolio dependence differs.
families={}
for common in range(6):
 core=tuple(range(common));width=6-common
 families[f'common_{common}']=[core+tuple(range(common+j*width,common+(j+1)*width)) for j in range(5)]
# Same maximum pair overlap as common_4 but different topology (cyclic sliding).
families['cycle_4']=[tuple(range(2*j,2*j+6)) for j in range(5)]
# Mixed overlaps, chosen structurally, no real draw information.
families['mixed']=[tuple(range(0,6)),tuple(range(1,7)),tuple(range(7,13)),tuple(range(10,16)),tuple(range(15,21))]
names=list(families)
masks=np.array([[np.bitwise_or.reduce(bit[list(t)]) for t in ts] for ts in families.values()],np.uint64)
dist=np.zeros((len(names),7),np.int64);ticket_dist=np.zeros((len(names),7),np.int64)
started=time.monotonic();total=0
# Enumerate all C(45,6) exact main-number sets in chunks.
it=itertools.combinations(range(N),6);chunk=150000
while True:
 vals=list(itertools.islice(it,chunk))
 if not vals:break
 arr=np.asarray(vals,dtype=np.int8)
 dmask=np.bitwise_or.reduce(bit[arr],axis=1)
 total+=len(vals)
 for j in range(len(names)):
  matches=np.bitwise_count(dmask[:,None]&masks[j])
  dist[j]+=np.bincount(matches.max(1),minlength=7)
  ticket_dist[j]+=np.bincount(matches.ravel(),minlength=7)
 if total%1500000==0:print('main combinations',total,'/',C6,flush=True)
assert total==C6 and np.all(dist.sum(1)==C6)
expected=np.array([math.comb(6,k)*math.comb(39,6-k) for k in range(7)])
assert np.all(ticket_dist==5*expected[None,:])
def cover7(ts):
 # Official seven-number set is uniformly random. A ticket is 1st or 2nd
 # exactly when its six labels are a subset of that seven-set.
 return {tuple(sorted((*t,i))) for t in ts for i in range(N) if i not in t}
out={}
for j,(name,ts) in enumerate(families.items()):
 assert len(set(ts))==5 and all(len(t)==len(set(t))==6 for t in ts)
 overlaps=[len(set(x)&set(y)) for x,y in itertools.combinations(ts,2)]
 covered=cover7(ts)
 # For any pair of distinct 6-sets, duplicate 7-set possible iff overlap=5.
 assert (len(covered)==195)==(max(overlaps)<=4)
 out[name]={'common_label_count':int(name[-1]) if name.startswith('common_') else None,
 'max_pair_overlap':max(overlaps),'pair_overlap_counts':{str(k):overlaps.count(k) for k in range(6)},
 'distinct_covering_seven_sets':len(covered),'duplicate_seven_set_exposures':195-len(covered),
 'prob_second_plus':len(covered)/C7,'prob_first':5/C6,
 'prob_at_least_one_3plus':int(dist[j,3:].sum())/C6,
 'prob_at_least_one_4plus':int(dist[j,4:].sum())/C6,
 'prob_at_least_one_5plus':int(dist[j,5:].sum())/C6,
 'expected_max_matches':float(np.arange(7)@dist[j]/C6),
 'expected_ticket_matches':float(np.arange(7)@ticket_dist[j]/(5*C6)),
 'main_max_counts':dist[j].tolist(),'ticket_counts':ticket_dist[j].tolist()}
# Independently brute force small universe: 8 choose 3, bonus produces 4-set;
# generalizes rank n and n-1+bonus equivalence and enumeration.
small=[(0,1,2),(0,1,3),(4,5,6)]
seven={tuple(sorted((*t,x))) for t in small for x in range(8) if x not in t}
hits=0;draws=0
for main in itertools.combinations(range(8),3):
 for b in range(8):
  if b in main:continue
  draws+=1;hits+=any(len(set(t)&set(main))==3 or (len(set(t)&set(main))==2 and b in t) for t in small)
assert hits*math.comb(8,4)==len(seven)*draws
r={'version':'V5.29','scope':'exact mathematical fair-draw portfolio coverage; abstract labels only, no predictions or purchases','source_v528_sha256':hashlib.sha256((P/'result_V5_28.json').read_bytes()).hexdigest(),
 'main_combinations_enumerated':total,'seven_set_space':C7,'families':out,'max_second_plus_probability_5_distinct':195/C7,
 'max_second_plus_equivalent':35/C6,'single_ticket_second_plus_probability':7/C6,'single_ticket_expected_main_matches':.8,'small_universe_check':{'draws':draws,'hits':hits,'covering_4_sets':len(seven),'pass':True},
 'proof':'Each distinct six-set covers 39 possible uniform seven-sets; unions cannot exceed 195. Two distinct tickets share a covered seven-set iff their overlap is 5; any pair max overlap <=4 attains the bound. Each unique 6-set has identical first and second probability. No number pattern has higher marginal chance under fair independent draws.',
 'elapsed_seconds':round(time.monotonic()-started,2),'numpy_version':np.__version__}
(P/'result_V5_29.json').write_text(json.dumps(r,indent=2)+'\n')
with (P/'portfolio_comparisons.csv').open('w',newline='') as f:
 cols=['family','max_pair_overlap','distinct_covering_seven_sets','prob_second_plus','prob_first','prob_at_least_one_3plus','prob_at_least_one_4plus','prob_at_least_one_5plus','expected_max_matches','expected_ticket_matches']
 wr=csv.DictWriter(f,fieldnames=cols);wr.writeheader()
 for k,v in out.items():wr.writerow({'family':k,**{c:v[c] for c in cols[1:]}})
print(json.dumps(r,indent=2),flush=True)
