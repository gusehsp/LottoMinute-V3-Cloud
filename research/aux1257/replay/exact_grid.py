import numpy as np,math,json,csv,hashlib
from scipy.stats import hypergeom
from pathlib import Path
R=json.loads(Path('summary.json').read_text())
D={}
for f in ['history_1254.csv','verified_draw_1255.csv','verified_draw_1256.csv']:
 for row in list(csv.reader(open(f)))[1:]:
  if row:D[int(row[0].replace(',',''))]=set(map(int,row[-7:-1]))
# Six tickets with 5 double positions and 1 single, four with 6 singles.
# Condition on the number k of winning balls in the 15 double positions.
def prob(k,threshold):
 return 4*hypergeom.sf(threshold-1,30,6-k,6)+6*sum(hypergeom.pmf(j,15,k,5)*hypergeom.sf(threshold-j-1,30,6-k,1) for j in range(6))
P=np.array([[prob(k,r) for r in [4,5,6]] for k in range(7)])
base=hypergeom.pmf(np.arange(7),45,15,6)@P
np.testing.assert_allclose(base,np.array([113500,2350,10])/math.comb(45,6))
mat=np.zeros((556,4),int)
with open('replay.csv') as f:
 import ast,collections
 for r in csv.DictReader(f):
  if r['method']!='grid':continue
  t=int(r['round']);a=ast.literal_eval(r['tickets']);cnt=collections.Counter(sum(a,[]))
  doubles={x for x in cnt if cnt[x]==2}
  assert sorted(cnt.values())==[1]*30+[2]*15
  assert sorted(len(set(g)&doubles) for g in a)==[0]*4+[5]*6
  mat[t-701,R['seeds'].index(int(r['seed']))]=len(D[t]&doubles)
q=P[mat].mean(1)
R2=dict(grid_averaged=q.sum(0).tolist(),uniform=(556*base).tolist(),grid_blocks=q.reshape(4,139,3).sum(1).tolist(),double_matches=mat.sum(0).tolist(),exact_conditional_table=P.tolist())
print(R2)
Path('exact.json').write_text(json.dumps(R2,indent=2)+'\n')
null=np.vstack([np.random.default_rng(i).multinomial(556,hypergeom.pmf(np.arange(7),45,15,6),25000) for i in range(125801,125805)])@P
obs=P[mat[:,0]].sum(0)
R2.update(first_seed=obs.tolist(),upper_p=((1+(null>=obs-1e-11).sum(0))/100001).tolist(),null95=np.percentile(null,[2.5,97.5],axis=0).tolist())
print(R2['first_seed'],R2['upper_p'],R2['null95'])
Path('exact.json').write_text(json.dumps(R2,indent=2)+'\n')
