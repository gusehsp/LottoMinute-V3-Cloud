"""V13.0 retrospective engine, Python 3.11+ standard library. No network or purchases."""
import argparse,csv,hashlib,json,math,random,sqlite3,time
from pathlib import Path
from itertools import combinations
from statistics import mean
P=6/45
N=range(45)
PIN='506f857fb13dfabb5ba2de53bcad57702fde01191b801dc5351a3eae59823200'
def dump(v):return json.dumps(v,sort_keys=True,separators=(',',':'))
def digest(v):return hashlib.sha256(dump(v).encode()).hexdigest()
def check(ok):
    if not ok:raise ValueError('input, state or score mismatch')
def load(history,folder):
    with history.open(encoding='utf-8-sig') as f: records=list(csv.reader(f))[1:1255]
    check(len(records)==1254)
    for t in (1255,1256):
        with (folder/f'verified_draw_{t}.csv').open(encoding='utf-8-sig') as f:
            extra=list(csv.reader(f))[1:]
            check(len(extra)==1)
            records.extend(extra)
    rows=[]
    for t,r in enumerate(records,1):
        g=[int(i)-1 for i in r[2:9]]
        check(int(r[0])==t and len(set(g))==7 and min(g)>=0 and max(g)<45)
        rows.append(sorted(g[:6])+g[6:])
    reg=json.loads((folder/'round_1257.json').read_text(encoding='utf-8-sig'))
    check(reg.pop('registration_sha256')==PIN==digest(reg))
    return rows
def initial():
    return dict(t=0,counts=[0]*45,gap=[0]*45,tot=[0]*9,miss=[0]*9,
        pairs=[[0]*45 for _ in N],slow=[P]*45,fast=[P]*45,err=[0.]*45,
        prev=[],loss=[0.]*6)
def group(z):return [sorted(z[i:i+6]) for i in range(0,30,6)]
def predict(s,seed):
    t=s['t'];c=s['counts'];m=s['pairs']
    # 1 frequency, 2 gap-specific nonappearance, 3 pair association,
    # 4 two-speed drift, 5 lagged errors, plus a uniform expert.
    freq=[(v+60*P)/(t+60) for v in c]
    absent=[1-(s['miss'][g]+260)/(s['tot'][g]+300) for g in s['gap']]
    assoc=[mean((m[i][j]+40*5/44)/(c[j]+40) for j in s['prev'] if i!=j) for i in N] if t else [P]*45
    drift=[a-b for a,b in zip(s['fast'],s['slow'])]
    signals=[freq,absent,assoc,drift,s['err'],[P]*45]
    probs=[]
    for xs in signals:
        center=mean(xs);scale=min(.25,.04/max(1e-9,max(abs(x-center) for x in xs)))
        probs.append([P+scale*(x-center) for x in xs])
    # 7 online mixing by discounted squared loss relative to uniform
    weights=[math.exp(-6*x) for x in s['loss']]
    weights=[w/sum(weights) for w in weights]
    q=[sum(w*r[i] for w,r in zip(weights,probs)) for i in N]
    check(abs(sum(q)-6)<1e-9)
    ids=list(N);random.Random(seed*10000+t).shuffle(ids)
    order=sorted(ids,key=q.__getitem__,reverse=True)
    # 6 evaluate whole tickets using their product-model five-or-more mass,
    # with shrinkage for pair co-occurrence. Choose among fixed candidate layouts.
    odds=[x/(1-x) for x in q];total=sum(odds)
    def score(g):
        mass=math.prod(odds[i] for i in g)*(1+(total-sum(odds[i] for i in g))*sum(1/odds[i] for i in g))
        residual=sum(m[i][j]-5*(c[i]+c[j])/43 for i,j in combinations(g,2))
        return mass*math.exp(.05*residual/(50+t)**.5)
    layouts=[group(order)]
    rng=random.Random(91000+seed*10000+t)
    for _ in range(12):layouts.append(group(rng.sample(order[:30],30)))
    best=max(layouts,key=lambda gs:sum(score(g) for g in gs))
    check(len(set(sum(best,[])))==30)
    return dict(games=best,control=group(ids),plain=layouts[0],p=q,w=weights),probs
def grade(gs,truth,b):
    h=[len(truth.intersection(g)) for g in gs]
    return [max(h),sum(h),int(any(k==6 or (k==5 and b in g) for k,g in zip(h,gs)))]
def learn(s,g,pred,experts,cap):
    truth=set(g[:6]);b=g[6]
    scores=[grade(pred[k],truth,b) for k in ('games','control','plain')]
    y=[int(i in truth) for i in N]
    q=pred['p'];u=P*(1-P)
    def loss(a):return sum((a[i]-y[i])**2 for i in N)/45
    s['loss']=[.98*v+loss(a)-u for v,a in zip(s['loss'],experts)]
    # Bounded post-label rehearsal. Only its capped residual enters the next round.
    fit=q.copy();best=scores[0][0];steps=stale=0
    while best<5 and steps<cap and stale<4:
        steps+=1
        fit=[x+.003*(v-x) for x,v in zip(fit,y)]
        now=grade(group(sorted(N,key=fit.__getitem__,reverse=True)),truth,b)[0]
        stale=0 if now>best else stale+1
        best=max(best,now)
    for i in N:
        k=s['gap'][i]
        s['tot'][k]+=1;s['miss'][k]+=1-y[i]
        s['gap'][i]=0 if y[i] else min(8,k+1)
        s['counts'][i]+=y[i]
        s['fast'][i]+=.08*(y[i]-s['fast'][i])
        s['slow'][i]+=.015*(y[i]-s['slow'][i])
        s['err'][i]=.95*s['err'][i]+.02*(y[i]-q[i])+.2*(fit[i]-q[i])
    for i,j in combinations(g[:6],2):
        s['pairs'][i][j]+=1;s['pairs'][j][i]+=1
    s['prev']=g[:6];s['t']+=1
    return dict(scores=scores,brier=loss(q),fit=best,steps=steps,missed=sorted(truth-set(sum(pred['games'],[]))))
def replay(rows,path,seed=13001,cap=12):
    check(1<=len(rows)<=1256 and 0<=cap<=12)
    from contextlib import closing
    with closing(sqlite3.connect(path)) as db:
        return _replay(db,rows,seed,cap)
def _replay(db,rows,seed,cap):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS first_pick(t INTEGER PRIMARY KEY,pred TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS results(t INTEGER PRIMARY KEY,draw TEXT NOT NULL,score TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS checkpoint(id INTEGER PRIMARY KEY,config TEXT,state TEXT);
    """)
    conf=dump([seed,cap,hashlib.sha256(Path(__file__).read_text(encoding="utf8").strip().encode()).hexdigest()])
    rec=db.execute('SELECT config,state FROM checkpoint WHERE id=1').fetchone()
    s=initial() if not rec else json.loads(rec[1])
    check(not rec or rec[0]==conf)
    done=db.execute('SELECT t,draw FROM results ORDER BY t').fetchall()
    check(len(done)==s['t']<=len(rows) and all(i==t and json.loads(g)==rows[i-1] for i,(t,g) in enumerate(done,1)))
    for t in range(s['t']+1,len(rows)+1):
        pred,experts=predict(s,seed)
        with db:
            db.execute('INSERT OR IGNORE INTO first_pick VALUES(?,?)',(t,dump(pred)))
            check(db.execute('SELECT pred FROM first_pick WHERE t=?',(t,)).fetchone()[0]==dump(pred))
        g=rows[t-1]
        score=learn(s,g,pred,experts,cap)
        with db:
            db.execute('INSERT INTO results VALUES(?,?,?)',(t,dump(g),dump(score)))
            db.execute('INSERT OR REPLACE INTO checkpoint VALUES(1,?,?)',(conf,dump(s)))
    result=[json.loads(v) for v, in db.execute('SELECT score FROM results ORDER BY t')]
    return result,s
