from predict43 import history
from joint_V5_42 import *
from collections import Counter
def count(T,n=45):
    rows=[frozenset(t) for t in T]
    assert len(rows)==5 and all(len(t)==6 and t<=set(range(n)) for t in rows)
    return Counter(t|{j} for t in rows for j in range(n) if j not in t)
def common(k):
    return [list(range(k))+list(range(k+i*(6-k),k+(i+1)*(6-k))) for i in range(5)]
def check():
    g=np.random.default_rng(545)
    for n in (8,10,12):
        for _ in range(50):
            T=g.random((5,n)).argsort(1)[:,:6]
            c=count(T,n)
            for s in combinations(range(n),7):
                S=frozenset(s)
                for b in S:
                    main=S-{b}
                    hits=sum(len(main.intersection(t))==6 or (len(main.intersection(t))==5 and b in t) for t in T)
                    assert hits==c[S]
def replay():
    h=history();q=signals(h[:-1]);out={};rows=[]
    for arm,label in enumerate(['model','uniform']):
        hist=Counter();actual=Counter();events=set()
        for seed in range(542800+10*arm,542804+10*arm):
            g=np.random.default_rng(seed);Q=np.repeat(q,5,axis=0)
            x=sample(Q,g) if not arm else g.random(Q.shape).argsort(1)[:,:6]
            for i,T in enumerate(x.reshape(-1,5,6)):
                inter=max(len(set(t)&set(u)) for t,u in combinations(T,2))
                c=count(T);hist[inter]+=1
                assert (len(c)==195)==(inter<=4)
                assert sum(c.values())==195
                win=frozenset(h[i+1]);hits=c[win]
                actual['top2']+=hits
                for t in T:
                    m=len(set(t)&set(h[i+1,:6]));b=h[i+1,6] in t
                    actual['matches']+=m;actual['ge4']+=int(m>=4);actual['ge5']+=int(m>=5)
                    actual['four_bonus']+=int(m==4 and b);actual['second']+=int(m==5 and b);actual['first']+=int(m==6)
                    if m>=5:events.add((i,tuple(sorted(t))))
                rows.append([label,seed,701+i,inter,len(c),hits])
        assert actual['second']+actual['first']==actual['top2']
        out[label]=dict(max_overlap=dict(hist),totals=dict(actual),distinct_ge5=len(events),mean=actual['matches']/11080)
    with open('replay45.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['arm','seed','round','max_pair_overlap','covered_7sets','top2_hits']);w.writerows(rows)
    return out,dict(Counter(r[4] for r in rows))
def run():
    check()
    cases={f'common_{k}':common(k) for k in range(7)}
    cases['same_seven']=[list(set(range(7))-{i}) for i in range(5)]
    cases['one_pair']=common(0);cases['one_pair'][1]=[0,1,2,3,4,6]
    table={}
    for name,T in cases.items():
        c=count(T);d=len(c)
        table[name]=dict(covered=d,multiplicity=dict(Counter(c.values())),probability=d/comb(45,7),one_in=comb(45,7)/d,relative_loss=1-d/195)
    assert [r['covered'] for r in table.values()]==[195]*5+[185,39,191,194]
    out,hist=replay()
    N=comb(45,6)
    random_distinct=1
    from fractions import Fraction
    for i in range(5):random_distinct*=Fraction(N-7-i,N-i)
    r=dict(version='V5.45',assumption='fair unordered 7-set. At least one first or second prize among five.',denominator=comb(45,7),cases=table,uniform_distinct_mean_probability=float(1-random_distinct),relative_gain_over_uniform_distinct=float(Fraction(195,comb(45,7))/(1-random_distinct)-1),replay=out,coverage_hist=hist,scope='V5.42 tickets replayed, 701-1254 exploratory only. Not new hits or prospective validation. No statistical model selection.',test='150 small portfolios, all seven sets and bonus assignments, n=8,10,12',sha256={f:sha(f) for f in ['overlap45.py','joint_V5_42.py','predict43.py','history_1254.csv','replay45.csv']})
    Path('result_V5_45.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
