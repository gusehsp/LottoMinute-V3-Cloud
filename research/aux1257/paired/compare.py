import csv,math,subprocess,tempfile,json,itertools,hashlib
from pathlib import Path
files=['lotto_1257_10sets.csv','lotto_1257_10sets_v2.csv']
T=[[list(map(int,r[-6:])) for r in list(csv.reader(open(f,encoding='utf-8-sig')))[1:]] for f in files]
assert T[0][:5]==T[1][:5]
for g in T:
 assert len(g)==10 and all(len(set(a))==6 for a in g)
 assert len(set(sum(g,[])))==45 and max(len(set(a)&set(b)) for a,b in itertools.combinations(g,2))==1
with tempfile.TemporaryDirectory() as folder:
 exe=folder+'/pair'
 subprocess.run(['g++','-O3','-march=native','paired.cpp','-o',exe],check=True)
 rows=subprocess.check_output([exe],input=' '.join(str(x) for g in T for a in g for x in a),text=True)
r=[list(map(int,x.split())) for x in rows.splitlines()]
N=math.comb(45,6);M=r[:7];B=r[7:9]
assert sum(map(sum,M))==N and sum(map(sum,B))==39*N
results={'joint_best':M,'second':B,'thresholds':{},'sensitivity':{}}
for k in range(2,7):
 a,b,c=[sum(M[i][j] for i in range(7) for j in range(7) if (i>=k,j>=k)==flag) for flag in [(True,False),(False,True),(True,True)]]
 results['thresholds'][k]=[a,b,c,b-a]
 if k>=4:assert a==b and a+c==10*sum(math.comb(6,i)*math.comb(39,6-i) for i in range(k,7))
assert B[1][0]==B[0][1] and sum(B[1])==2340
for g in range(2):
 counts=r[9+45*g:9+45*(g+1)]
 for k in (3,4,5):
  win=sum(M[i][j] for i in range(7) for j in range(7) if (i,j)[g]>=k)
  assert sum(x[k-3] for x in counts)==6*win
  # Alternative scenario: one unknown number gives each draw containing it 20% extra weight.
  p=[(win+.2*x[k-3])/(N+.2*math.comb(44,5)) for x in counts]
  results['sensitivity'][f'v{g+1}_k{k}']=[min(p),sum(p)/45,max(p)]
  assert abs(sum(p)/45-win/N)<1e-12
results['sha256']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files+['compare.py','paired.cpp']}
print(results)
Path('paired.json').write_text(json.dumps(results,indent=2))
# Independently rebuild the rare-event sets by swapping one number.
def near(group):
 five=set();second=set()
 for ticket in group:
  a=frozenset(ticket);five.add(a)
  for x in a:
   for y in set(range(1,46))-a:
    u=(a-{x})|{y};five.add(u);second.add((u,x))
 return five,second
(a,x),(b,y)=map(near,T)
assert [len(a-b),len(b-a),len(a&b)]==results['thresholds'][5][:3]
assert [len(x-y),len(y-x),len(x&y)]==[B[1][0],B[0][1],B[1][1]]
assert results['thresholds'][3][-1]==1265
