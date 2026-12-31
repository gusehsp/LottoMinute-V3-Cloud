"""V13.0 audit and CLI. The first draw initializes state. No 1257 forecasts."""
from engine130 import *
import tempfile
def report(rs):
    def one(i):
        a=[r['scores'][i] for r in rs]
        return dict(mean=mean(x[1] for x in a)/5,hits=[sum(x[0]>=k for x in a) for k in (3,4,5,6)],
            top2=sum(x[2] for x in a))
    return dict(n=len(rs),model=one(0),random=one(1),rankOnly=one(2),
                brier=mean(r['brier'] for r in rs),uniform=P*(1-P),
                drills=sum(r['steps'] for r in rs),afterLabel5=sum(r['fit']>=5 for r in rs))
def paired(a,b):
    def compare(k):
        w=sum(r['scores'][0][0]>=k>s['scores'][0][0] for r,s in zip(a,b))
        l=sum(s['scores'][0][0]>=k>r['scores'][0][0] for r,s in zip(a,b))
        return [w,l,min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))]
    return [compare(k) for k in [3,4,5]]
def audit(rows,path,out):
    tmpdir=tempfile.TemporaryDirectory() if path==':memory:' else None
    if tmpdir:path=Path(tmpdir.name)/'main.sqlite'
    a,state=replay(rows,path)
    db=sqlite3.connect(path)
    check(db.execute('pragma integrity_check').fetchone()[0]=='ok')
    picks=[json.loads(v) for v, in db.execute('select pred from first_pick order by t')]
    check(len(picks)==len(a)==1256)
    db.close()
    if tmpdir:tmpdir.cleanup()
    # Recompute all choices from the prior prefix; synthetic label changes cannot affect them.
    s=initial()
    for t,g in enumerate(rows):
        first,experts=predict(s,13001)
        check(first==picks[t])
        if t in (1,526,700,977,1253,1255):
            clone=json.loads(dump(s))
            learn(clone,[0,1,2,3,4,5,6],first,experts,12)
            check(first==picks[t] and predict(s,13001)[0]==first)
        check(learn(s,g,first,experts,12)==a[t])
    check(state==s)
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)/'resume.sqlite'
        replay(rows[:6],tmp)
        check(replay(rows[:18],tmp)[0]==a[:18])
        altered=[g.copy() for g in rows[:18]]
        altered[3]=list(range(7)) if altered[3]!=list(range(7)) else list(range(1,8))
        try:replay(altered,tmp)
        except ValueError:pass
        else:raise AssertionError('changed prefix accepted')
    zero,_=replay(rows,':memory:',cap=0)
    alts={}
    for seed in [13002,13003]:
        trial,_=replay(rows,':memory:',seed)
        alts[seed]=report(trial[700:1254])
    # 8: flag overfitting and compare against uniform and no-rehearsal.
    focus=a[700:1254]
    summary=dict(version='13.0',mode='historical replay only',history_sha256=digest(rows),through=state['t'],
        first_pick_sha256=digest(picks),state_sha256=digest(state),seed=13001,spend_krw=0,
        allAfterWarmup=report(a[1:]),early=report(a[1:700]),compare=report(focus),
        first=report(a[700:977]),last=report(a[977:1254]),noDrill=report(zero[700:1254]),
        paired=paired(focus,zero[700:1254]),seeds=alts,rare=[i+1 for i,r in enumerate(a) if i and r['scores'][0][0]>=5],
        promote=False,official1257='unchanged and excluded')
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('summary130',summary),('state130',dict(history=digest(rows),seed=13001,state=state))]:
        (out/(name+'.json')).write_text(dump(obj)+'\n',encoding='utf8')
    # Numeric strings of 60 digits, five consecutive groups of six 2-digit balls.
    def encode(gs):return ''.join(f'{i+1:02d}' for g in gs for i in g)
    with (out/'ledger130.csv').open('w',encoding='ascii',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow(['round','research','random','first_best','control_best','top2','post_label_best','updates'])
        for t in range(1,len(a)):
            v=a[t];wr.writerow([t+1,encode(picks[t]['games']),encode(picks[t]['control']),
                 v['scores'][0][0],v['scores'][1][0],v['scores'][0][2],v['fit'],v['steps']])
    root=Path(__file__).parent
    if (root/'v13').is_dir():
        reference=[]
        for f in sorted((root/'v13').glob('ledger_*.csv'),key=lambda f:int(f.stem.split('_')[1])):
            reference.extend(f.read_text().splitlines()[1:])
        actual=(out/'ledger130.csv').read_text().splitlines()[1:]
        check(len(actual)==1255 and actual==reference)
        frozen=json.loads((root/'state130.json').read_text())['state']
        def compare(x,y):
            if isinstance(x,dict):
                check(x.keys()==y.keys())
                return max(compare(x[k],y[k]) for k in x)
            if isinstance(x,list):
                check(len(x)==len(y))
                return max((compare(a,b) for a,b in zip(x,y)),default=0)
            if isinstance(x,int):check(x==y)
            return abs(x-y)
        delta=compare(frozen,state)
        print('All 1255 ledger rows identical. Max state difference:',delta)
        check(delta<1e-10)
    print(dump(summary))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--history',type=Path,default=Path('data/draws.csv'))
    ap.add_argument('--folder',type=Path,default=Path(__file__).parent/'prospective')
    ap.add_argument('--db',default=':memory:')
    ap.add_argument('--out',type=Path,default=Path('out130'))
    opt=ap.parse_args()
    audit(load(opt.history,opt.folder),opt.db,opt.out)
