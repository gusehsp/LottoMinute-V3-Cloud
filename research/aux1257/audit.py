import csv,hashlib,math,json,itertools,subprocess,tempfile
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
root=Path('data')
reg=root/'round_1257.json'
assert sha(reg)=='0c282c01a0519256b72aee275e00d610a1e97842289b25d094c52fc6cfa55fbb'
R=json.loads(reg.read_text())
f='lotto_1257_10sets.csv'
T=[list(map(int,r[-6:])) for r in list(csv.reader(open(f,encoding='utf-8-sig')))[1:]]
assert len(T)==10 and T[:5]==R['research']
assert set(sum(T,[]))==set(range(1,46)) and all(len(set(x))==6 for x in T)
assert max(len(set(x)&set(y)) for x,y in itertools.combinations(T,2))==1
D={}
for name in ['history_1254.csv','verified_draw_1255.csv','verified_draw_1256.csv']:
 assert sha(root/name)==R['source_sha256'][name]
 for r in list(csv.reader(open(root/name,encoding='utf-8-sig')))[1:]:
  if r:
   a=list(map(int,r[-7:]));assert len(set(a))==7 and 1<=min(a)<=max(a)<=45
   D[int(r[0].replace(',',''))]=a[:6]
assert sorted(D)==list(range(1,1257))
with tempfile.TemporaryDirectory() as folder:
 exe=folder+'/count'
 subprocess.run(['g++','-O3','-march=native','exhaustive.cpp','-o',exe],check=True)
 data=''.join(' '.join(map(str,x))+'\n' for x in T+list(D.values()))
 out=subprocess.check_output([exe],input=data,text=True)
z=[list(map(int,r.split())) for r in out.splitlines()]
N=math.comb(45,6)
hist=z[:3];mult=z[3];past=dict(z[5:])
assert sum(past.values())==sum(mult)==N and sum(k*v for k,v in past.items())==1256*235
assert sum(mult[3:])==0 and sum(mult[1:])==sum(hist[2][3:])
assert sum(i*x for i,x in enumerate(mult))==10*sum(math.comb(6,j)*math.comb(39,6-j) for j in range(3,7))
for h,m in zip(hist,[5,5,10]):
 assert sum(h)==N and sum(h[4:])==m*11350 and sum(h[5:])==m*235 and h[6]==m
assert z[4][0]==2340
result=dict(round=1257,scope='pre-draw, separate additional five, no real spending',denominator=N,best_hit_histogram=hist,multiplicity3=mult,second_outcomes=z[4][0],second_probability=z[4][0]/(39*N),past5plus_frequency=past,random10={})
for k in [3,4,5,6]:
 num=sum(math.comb(6,j)*math.comb(39,6-j) for j in range(k,7))
 result['random10'][k]=1-math.comb(N-num,10)/math.comb(N,10)
print(result)
print([[100*sum(h[k:])/N for k in [3,4,5,6]] for h in hist])
result['sha256']={p:sha(p) for p in [f,'audit.py','exhaustive.cpp']}
# Independent chronological check using a sparse index. Evaluate before updating.
from collections import Counter
counts=Counter();replays=[0,0];opps=[0,0];active=[0,0]
for t in range(1,1257):
 main=set(D[t]);pool=[sum(1<<v for v in main)]
 pool.extend(pool[0]^(1<<u)^(1<<v) for u in main for v in set(range(1,46))-main)
 assert len(set(pool))==235
 for k in (1,2):
  opps[k-1]+=active[k-1]
  replays[k-1]+=sum(counts[x]>=k for x in pool)
 for x in pool:
  counts[x]+=1
  if counts[x]<=2:active[counts[x]-1]+=1
assert Counter(counts.values())=={k:v for k,v in past.items() if k}
result['walk_forward']={'opportunities':opps,'observed':replays,'expected':[v*235/N for v in opps]}
print(result['walk_forward'])
Path('results.json').write_text(json.dumps(result,indent=2)+'\n')
