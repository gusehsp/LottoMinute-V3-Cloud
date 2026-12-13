import json, random, pathlib, math
from collections import Counter
from research import read_draws, DEFAULT_DRAWS
P=pathlib.Path("data/v55-checkpoint.json")
def run():
 d=read_draws(DEFAULT_DRAWS,[])
 rng=random.Random(5501)
 state=json.loads(P.read_text()) if P.exists() else None
 if state:
  def tup(x): return tuple(map(tup,x)) if isinstance(x,list) else x
  rng.setstate(tup(state["rng"]))
  pop=state["population"]; trace=state["trace"]
 else:
  pop=[[rng.uniform(-1,1) for _ in range(7)] for _ in range(200)];trace=[]
 features=[]
 for i in range(1,len(d)):
  prev=d[i-1]["main"]
  a=[]
  for lag in (1,5,10,20,50,100):
   c=Counter(n for row in d[max(0,i-lag):i] for n in row["main"])
   a.append([c[n]/min(i,lag) for n in range(1,46)])
  a.append([sum(abs((n-1)%7-(x-1)%7)<=2 and abs((n-1)//7-(x-1)//7)<=2 for x in prev)/6 for n in range(1,46)])
  features.append((list(zip(*a)),set(d[i]["main"])))
 def evaluate(w,start,end):
  h=[0]*7
  for a,actual in features[start:end]:
   order=sorted(range(45),key=lambda n:sum(x*y for x,y in zip(w,a[n])),reverse=True)
   for j in range(5):h[sum(n+1 in actual for n in order[j*6:j*6+6])]+=1
  return h
 def fitness(w):
  s=[]
  for a,b in ((0,266),(266,532),(532,799)):
   h=evaluate(w,a,b);s.append((sum(i*x for i,x in enumerate(h))+.5*h[3]+2*h[4]+5*h[5]+10*h[6])/((b-a)*5))
  return sum(s)/3-.5*(max(s)-min(s))-.015*sum(x*x for x in w)
 for _ in range(min(1,100-len(trace))):
  ranked=sorted(((fitness(w),w) for w in pop),reverse=True)
  trace.append(ranked[0][0]);elite=[w for _,w in ranked[:20]];pop=elite[:]
  while len(pop)<200:
   a,b=rng.choice(elite),rng.choice(elite)
   pop.append([rng.choice((x,y))+(rng.uniform(-.15,.15) if rng.random()<.2 else 0) for x,y in zip(a,b)])
  tmp=P.with_suffix(".tmp");tmp.write_text(json.dumps(dict(population=pop,trace=trace,rng=rng.getstate())));tmp.replace(P)
 print("completed generations",len(trace))
if __name__=="__main__":run()
