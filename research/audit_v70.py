import numpy as np, csv, json, hashlib, math
from scipy.stats import hypergeom,binom
from scipy.special import softmax
from pathlib import Path
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
reg=json.loads(Path('round_1257.json').read_text())
files=['history_1254.csv','verified_draw_1255.csv','verified_draw_1256.csv']
for f in files:assert sha(f)==reg['source_sha256'][f]
rows=sorted((int(r[0].replace(',','')),list(map(int,r[1:8] if f==files[0] else r[2:9]))) for f in files for r in list(csv.reader(open(f,encoding='utf-8-sig')))[1:] if r)
assert [i for i,x in rows]==list(range(1,1257))
assert all(len(set(x))==7 and min(x)>0 and max(x)<=45 for i,x in rows)
import ast,collections
D=dict(rows);N=math.comb(45,6)
inputs=['backtest60.csv']+[f'rounds_v6{i}.csv' for i in range(1,10)]
M=collections.defaultdict(lambda:collections.defaultdict(list))
byround=collections.defaultdict(lambda:collections.defaultdict(list))
for i,f in enumerate(inputs):
 for r in csv.DictReader(open(f)):
  t=int(r['round']);assert 701<=t<=1256
  key=f'6.{i}/'+next((r[k] for k in ['strategy','model','depth'] if k in r),'single' if i<2 else 'selected' if i==4 else 'graph')
  if i<3:
   tickets=[[int(r['n'+str(j)]) for j in range(1,7)]]
   h=[int(r['hits'])];b=[int(r['bonus'])]
  else:
   tickets=ast.literal_eval(r.get('tickets',r.get('selected')))
   h=ast.literal_eval(r['hits']);b=ast.literal_eval(r['bonus'])
  assert len(tickets)==len(h)==len(b)
  for a,z,c in zip(tickets,h,b):
   u=tuple(sorted(a));assert len(u)==len(set(u))==6 and 1<=min(u)<=max(u)<=45
   assert len(set(a)&set(D[t][:6]))==z and int(D[t][-1] in a)==c
   M[key][t].append((u,z,c));byround[t][u].append(key)
seen={};summary=[];unique=[]
for key,data in M.items():
 sig=tuple((t,tuple(sorted(u for u,_,_ in data[t]))) for t in sorted(data))
 assert all(len({v for u in us for v in u})==len(us)*6 for _,us in sig)
 assert sorted(data)==list(range(min(data),1257))
 alias=seen.get(sig,'')
 if not alias:seen[sig]=key;unique.append(key)
 values=[(z,c) for a in data.values() for _,z,c in a]
 summary.append([key,alias,min(data),len(data),len(values),np.mean([z for z,c in values]),sum(z>=4 for z,c in values),sum(z>=5 for z,c in values),sum(z==5 and c for z,c in values)])
with open('models_v70.csv','w') as f:
 w=csv.writer(f);w.writerow(['model','duplicate_of','first','rounds','tickets','mean','four_plus','five_plus','second']);w.writerows(summary)
# Enumerate every possible winning six-set with 5+ hits. For second prize the outgoing value must be the bonus.
bits=np.left_shift(np.int64(1),np.arange(45))
def coverage(tickets):
 a=np.array(list(tickets))-1
 mask=bits[a].sum(1)
 other=np.broadcast_to(bits,(len(a),45))[(mask[:,None]&bits)==0].reshape(len(a),39)
 swapped=(mask[:,None,None]^bits[a][:,:,None])|other[:,None,:]
 win=np.unique(np.r_[mask,swapped.ravel()]).size
 second=np.unique((swapped<<6)|a[:,:,None]).size
 return win,second
assert coverage([(1,2,3,4,5,6)])==(235,234)
assert coverage([(1,2,3,4,5,6),(7,8,9,10,11,12)])==(470,468)
events=[];p=[];raw=uniq=0
with open('coverage_v70.csv','w') as f:
 w=csv.writer(f);w.writerow(['round','raw','distinct','sets_5plus','outcomes_second','count_5plus','count_second'])
 for t in range(701,1257):
  a=byround[t];nr=sum(map(len,a.values()));raw+=nr;uniq+=len(a)
  win,second=coverage(a);p.append([win/N,second/(39*N)])
  c5=c2=0
  for u,labels in a.items():
   z=len(set(u)&set(D[t][:6]));s=z==5 and D[t][-1] in u
   if z>=5:
    c5+=1;c2+=s;events.append(dict(draw=t,ticket=u,hits=z,second=s,labels=labels))
  w.writerow([t,nr,len(a),win,second,c5,c2])
def fixed(ps):
 d=np.array([1.])
 for v in ps:d=np.convolve(d,[1-v,v])
 return d
p=np.array(p);d=fixed(p[:,0]);observed=len(set(e['draw'] for e in events))
seeds=list(range(70001,70005))
ctrl=np.concatenate([(np.random.default_rng(s).random((25000,len(p)))<p[:,0]).sum(1) for s in seeds])
# Select only on first 278 draws. Rank by 4+ count then total hits then model name.
eligible=[k for k in unique if min(M[k])==701 and len(M[k][701])==5]
def metric(k,lo,hi):
 hits=np.array([[z for _,z,_ in M[k][i]] for i in range(lo,hi)])
 return [int((hits>=4).sum()),int((hits>=5).sum()),int(hits.sum())]
early={k:metric(k,701,979) for k in eligible}
leader=min(eligible,key=lambda k:(-early[k][0],-early[k][2],k))
later=metric(leader,979,1257)
result=dict(version='V7.0',scope='retrospective V6 ticket logs only, frozen portfolios benchmark',raw=raw,distinct=uniq,models=len(M),unique=len(unique),aliases={s[0]:s[1] for s in summary if s[1]},events=events,expected=p.sum(0).tolist(),observed_rounds=observed,tail=float(d[observed:].sum()),null95=np.searchsorted(d.cumsum(),[.025,.975]).tolist(),seeds=seeds,mc_tail=float((ctrl>=observed).mean()),eligible=len(eligible),leader=leader,early=early[leader],late=later,late_expected4=278*5*hypergeom.sf(3,45,6,6),late_upper_p=binom.sf(later[0]-1,278,5*hypergeom.sf(3,45,6,6)))
print(result)
result['sha256']={f:sha(f) for f in files+inputs+['audit_v70.py','models_v70.csv','coverage_v70.csv','round_1257.json']}
Path('result_V7_0.json').write_text(json.dumps(result,indent=2)+chr(10))
