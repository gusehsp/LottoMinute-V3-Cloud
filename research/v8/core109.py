"""V10.9. Python 3.13, standard library. No external services."""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb, fsum
from pathlib import Path
from statistics import mean
import csv, json, random, sys

base=Path(__file__).parent
with open(sys.argv[1] if len(sys.argv)>1 else 'data/draws.csv') as f:
    rows=[];bonus=[]
    for i,row in enumerate(list(csv.reader(f))[1:1255],1):
        nums=list(map(int,row[2:9]))
        assert int(row[0])==i and len(set(nums))==7 and min(nums)>=1 and max(nums)<=45
        bonus.append(nums[6]-1)
        rows.append(sorted(j-1 for j in nums[:6]))
assert len(rows)==1254
p=6/45
N=754
M=comb(45,6)
levels=(3,4,5,6)
def upper(k,n,q):
    if k==0: return 1.0
    return min(1,fsum(comb(n,j)*q**j*(1-q)**(n-j) for j in range(k,n+1)))
n=Counter()
counts=defaultdict(Counter)
def inverse(keys):
    d=[p-sum((counts[key][j]+100*p)/(n[key]+100) for key in keys)/len(keys) for j in range(45)]
    scale=p/max(p,max(map(abs,d)))
    return [p+v*scale for v in d]



def plan(size):
    edges=list(combinations(range(5),2))
    extra={15:[(0,1),(1,2),(2,3),(3,4),(4,0)],18:[(0,1),(2,3)],20:[],25:[],30:[]}
    if size==25: edges=[(i,(i+1)%5) for i in range(5)]
    if size==30: edges=[]
    edges+=extra[size]
    for i in range(5):
        edges.extend([(i,)]*(6-sum(i in edge for edge in edges)))
    g=[tuple(j for j,e in enumerate(edges) if i in e) for i in range(5)]
    assert len(edges)==size and all(len(x)==6 for x in g)
    assert max(len(set(x)&set(y)) for x,y in combinations(g,2))<=2
    return g

from math import sqrt
sizes=[18,20,25,30]
plans={s:plan(s) for s in sizes}
def solve(A,b):
    mat=[a[:]+[v] for a,v in zip(A,b)]
    for j,r in enumerate(mat):
        pivot=r[j]
        assert pivot>0
        mat[j]=[x/pivot for x in r]
        for k,z in enumerate(mat):
            if k!=j:
                mat[k]=[x-z[j]*y for x,y in zip(z,mat[j])]
    return [r[-1] for r in mat]
def features(t):
    past=[Counter(j for row in rows[t-w:t] for j in row) for w in [4,13,52,104]]
    gap={j:52 for j in range(45)}
    for i in range(t-52,t):
        for j in rows[i]:gap[j]=t-1-i
    prev=set(rows[t-1])
    b=Counter(bonus[t-52:t])
    raw=[[x[j] for x in past]+[gap[j],b[j],int(j==bonus[t-1]),int(j-1 in prev)+int(j+1 in prev)] for j in range(45)]
    cols=[]
    for col in zip(*raw):
        mu=mean(col);sd=sqrt(mean((v-mu)**2 for v in col))
        cols.append([(v-mu)/(sd or 1) for v in col])
    return list(zip(*cols))
def null(size):
    dist=[comb(size,h)*comb(45-size,6-h)/M for h in range(7)]
    q=sum(dist[h]*(size-h)/39 for h in [5,6])
    assert abs(q-size/45*sum(comb(size-1,h)*comb(45-size,6-h)/comb(44,6) for h in [5,6]))<1e-12
    return dict(main=6*size/45,excludedHit=(6/45),joint=q,all7=dist[6]*(size-6)/39,second=30/M)
A=[[2000.*(j==k) for k in range(8)] for j in range(8)]

from math import exp,prod
layout=plans[18]
B=[[0.]*8 for _ in range(3)]
rng=random.Random(89001)

from math import log
from statistics import stdev,median
from bisect import bisect_left,bisect_right
from functools import lru_cache
controls=random.Random(983277)
training=random.Random(980087)
freq=Counter()
pos=[Counter(),Counter()]
neg=Counter()
def pattern(ticket):
    z=sorted(ticket)
    return (sum(z)//20,sum(i%2 for i in z), (z[-1]-z[0])//5,
        sum(y-x==1 for x,y in zip(z,z[1:])),len({i//7 for i in z}),len({i%7 for i in z}),
        len({(i+1)%10 for i in z}),len(prev.intersection(z)),
        int(lastbonus in z),sum(freq[i] for i in z)//5)
def targets(t):
    return [[tuple(rows[t])],[g+(bonus[t],) for g in combinations(rows[t],5)]]
def contrast(x):
    for i,v in enumerate(x):yield (i,v)
def train(t):
    for j,group in enumerate(targets(t)):
        for g in group:pos[j].update(contrast(pattern(g)))
    for _ in range(32):neg.update(contrast(pattern(training.sample(range(45),6))))

src=base.parent/'prospective-audit'/'registered.json'
for rec in json.loads((src if src.exists() else base/'registered.json').read_text()):
    if rec['round'] in (1255,1256):
        d=rec['draw']
        assert d['round']==rec['round']==len(rows)+1
        assert len(set(d['main']+[d['bonus']]))==7
        rows.append([x-1 for x in d['main']]);bonus.append(d['bonus']-1)
assert len(rows)==1256

import hashlib
archive=Path(sys.argv[2]) if len(sys.argv)>2 else base/'v71'
manifest=json.loads((archive/'manifest_v71.json').read_text())['sha256']
for name,hashcode in manifest.items():
    assert Path(name).name==name and hashlib.sha256((archive/name).read_bytes()).hexdigest()==hashcode
assert manifest['rounds_v71.csv']=='6f6d66ea6ce6b651685480ea77bc6d00272d2868e84430dc7231de1de42e40c4'
fixed=json.loads((archive/'round_1257.json').read_text())
copy=json.loads((src if src.exists() else base/'registered.json').read_text())[-1]
assert all(fixed[k]==copy[k] for k in ('research','control','round'))
def grade(games,t):
    assert len(games)==5 and all(len(g)==6 for g in games) and len(set().union(*games))==30
    hits=[len(set(rows[t])&g) for g in games]
    return (max(hits),sum(hits),int(any(h==5 and bonus[t] in g for h,g in zip(hits,games))),hits)
from math import prod
results=defaultdict(dict)
votes={};frozen={};ledger=[]
def midrank(values):
    return [sum(v>x for v in values)+(values.count(x)-1)/2 for x in values]
def rare_score(games,w):
    # Relative mass of all possible six-ball draws with at least five hits.
    total=sum(w)
    return sum(prod(w[j] for j in g)*(1+(total-sum(w[j] for j in g))*sum(1/w[j] for j in g)) for g in games)
def placements(order):
    return [[set(order[i] for i in idx[j:j+6]) for j in range(0,30,6)] for idx in perms]
with open(archive/'rounds_v71.csv') as f:
    for r in csv.DictReader(f):
        key='v71_'+r['mode'];t=int(r['round'])-1
        games=[{j-1 for j in g} for g in json.loads(r['tickets'])]
        if key=='v71_distinct':
            votes[t]=json.loads(r['votes_1_to_45'])
            frozen[t]=set().union(*games)
            assert len(votes[t])==45 and abs(sum(votes[t])-30)<1e-6
        value=grade(games,t)
        assert value[3]==json.loads(r['hits']) and t not in results[key]
        results[key][t]=value
for name in ('v71_raw','v71_distinct'):assert sorted(results[name])==list(range(700,1256))
perms=[]
for seed in [10001,10002,10003,10004]:
    g=random.Random(seed)
    for _ in range(16):perms.append(g.sample(range(30),30))
comparison=[]
# Independent model. Conditional six-subset mass proportional to product of odds.
from math import log2
info=[]
windows=[156,52,104,143,169,208,312,624]
keys105=['w'+str(u) for u in windows]
score105=Counter()
history105=[]
picks106=[]
bins108=[0]*9
trace108=[]
scores109=defaultdict(list)
rare109=[]
core109=defaultdict(list)
def score109(opts,common,truth,b):
    assert len(opts)==5 and all(len(g)==6 for g in opts)
    assert all(a&c==common for a,c in combinations(opts,2))
    union=set.union(*opts)
    assert len(union)==30-4*len(common)
    hs=[len(g&truth) for g in opts]
    return [max(hs),int(any(h==6 or (h==5 and b in g) for g,h in zip(opts,hs))),len(union&truth)]
methods108=['base','edge','learn','mixedOnly','votesOnly']
layouts108=['fixed','freq52','freq169']
def tie5(order,f,truth):
    # Each equal-frequency block assigns its hits to slots uniformly.
    from itertools import groupby
    blocks=[]
    offset=0
    for _,it in groupby(order,key=f.__getitem__):
        block=list(it)
        blocks.append((offset,len(block),len(set(block)&truth)))
        offset+=len(block)
    assert offset==30
    prob=0.
    for start in range(0,30,6):
        dist=[1.]+[0.]*6
        for pos,n,h in blocks:
            k=min(pos+n,start+6)-max(pos,start)
            if k<=0:continue
            probs=[comb(h,j)*comb(n-h,k-j)/comb(n,k) for j in range(k+1)]
            dist=[sum(dist[a-j]*probs[j] for j in range(min(a,k)+1)) for a in range(7)]
        assert abs(sum(dist)-1)<1e-10
        prob+=sum(dist[5:])
    assert prob<=1+1e-10
    return min(1.,prob)
def predict104(history):
    f=Counter(i for row in history[-156:] for i in row)
    weights=[(f[i]+300*p)/(156-f[i]+300*(1-p)) for i in range(45)]
    normal=[1.0]+[0.0]*6
    for v in weights:
        for j in range(6,0,-1):normal[j]+=v*normal[j-1]
    return weights,normal[6]
pairs=[[0]*45 for _ in range(45)]
freq7=[0]*45
triples=Counter()
audit=[]
def standard(a):
    mu=mean(a)
    sd=mean((v-mu)**2 for v in a)**0.5
    return [(v-mu)/(sd or 1) for v in a]
def update_pair(t):
    triples.update(combinations(sorted(rows[t]+[bonus[t]]),3))
    for i in rows[t]+[bonus[t]]:
        freq7[i]+=1
        for j in rows[t]+[bonus[t]]:
            if i!=j:pairs[i][j]+=1
for t in range(104):update_pair(t)
cases=[]
groupStats=[]
for t in range(1,104):
    for key in combinations(rows[t-1],3):counts[key].update(rows[t]);n[key]+=1
for t in range(104,len(rows)):
    X=features(t)
    prev=set(rows[t-1]);lastbonus=bonus[t-1]
    freq=Counter(i for g in rows[t-52:t] for i in g)
    keys=list(combinations(rows[t-1],3))
    if t>=500:
        co=solve(A,B[0])
        ridge=[round(sum(a*v for a,v in zip(co,x)),13) for x in X]
        ids=list(range(45));rng.shuffle(ids)
        inv=[round(x,13) for x in inverse(keys)]
        lists=[sorted(ids,key=s.__getitem__,reverse=True) for s in [ridge,inv]]
        mixed=sorted(ids,key=lambda j:sum(order.index(j) for order in lists))
        weights={k:log((pos[1][k]/6+10)/(neg[k]/32+10)) for k in set(neg)|set(pos[1])}
        def quality(games):
            return sum(weights.get(k,0) for g in games for k in contrast(pattern(g)))
        def group(order):
            return [set(order[j:j+6]) for j in range(0,30,6)]
        options=[group([mixed[i] for i in idx]) for idx in perms]
        games={'ridge':group(lists[0]),'inverse':group(lists[1]),'mixed':group(mixed),
               'v10':max(options,key=quality),'random':group(ids)}
        if t>=700:
            prior=midrank(votes[t])
            fused=[(prior[j]+mixed.index(j))/2 for j in range(45)]
            ranking=sorted(ids,key=fused.__getitem__)
            w=[2**((22-v)/44) for v in fused]
            choices=[group(ranking)]+placements(ranking)
            games['rankOnly']=choices[0]
            games['v101']=max(choices,key=lambda g:rare_score(g,w))
            games['oldScore']=max(choices,key=quality)
            assert all(set().union(*g)==set(ranking[:30]) for g in choices)
            # Marginal adjustment in integer units; constant shift removed.
            matrix=[[43*pairs[i][j]-6*(freq7[i]+freq7[j]) for j in ranking[:30]] for i in ranking[:30]]
            def pair_score(g):
                return sum(pairs[i][j] for game in g for i,j in combinations(game,2))
            values=[pair_score(g) for g in choices]
            games['together']=choices[values.index(max(values))]
            games['apart']=choices[values.index(min(values))]
            assert sum(triples.values())==35*t
            tv=[sum(triples[s] for g in opt for s in combinations(sorted(g),3)) for opt in choices]
            z=list(zip(standard(values),standard(tv)))
            for name,sign in [('joint',-1),('reverse',1),('triple',0)]:
                idx=min(range(65),key=lambda i:z[i][0]-sign*z[i][1] if sign else z[i][1])
                games[name]=choices[idx]
            odds,norm=predict104(rows[:t])
            order104=sorted(range(45),key=lambda j:(-odds[j],j))
            games['independent']=group(order104)
            games['repack']=group([j for j in order104 if j in ranking[:30]])
            winner105=max(keys105,key=score105.__getitem__)
            for key105,u in zip(keys105,windows):
                f105=Counter(i for row in rows[t-u:t] for i in row)
                ranked105=sorted(ranking[:30],key=lambda i:(-f105[i],i))
                games[key105]=group(ranked105)
                if u==156:
                    original105=(ranked105,f105)
                    games['descending']=group(sorted(ranking[:30],key=lambda i:(-f105[i],-i)))
            assert games['w156']==games['repack']
            games['adaptive']=games[winner105]
            # Rank fusion. Both lists use the same 30 numbers.
            short,long=games['w52'],games['w169']
            def ordered106(span):
                counts106=Counter(i for row in rows[t-span:t] for i in row)
                return sorted(ranking[:30],key=lambda i:(-counts106[i],i))
            s106,l106=ordered106(52),ordered106(169)
            assert group(s106)==short and group(l106)==long
            for label,a,b in [('equal',1,1),('short2',2,1),('long2',1,2)]:
                games[label]=group(sorted(s106,key=lambda j:(a*s106.index(j)+b*l106.index(j),j)))
            # Keep the three groups with most pair agreements. Repack the remaining twelve.
            def cross106(groups,other,order):
                def agreement(g):
                    return sum(comb(len(g&h),2) for h in other)
                keep=sorted(groups,key=agreement,reverse=True)[:3]
                rest=[i for i in order if i not in set.union(*keep)]
                return keep+[set(rest[:6]),set(rest[6:])]
            games['keepS']=cross106(short,long,l106)
            games['keepL']=cross106(long,short,s106)
            for label in ('equal','short2','long2','keepS','keepL'):
                assert set.union(*games[label])==set(s106)
            def recent106(k):
                prevhits=[results[k][i][0] for i in range(max(700,t-52),t)]
                return tuple(sum(v>=h for v in prevhits) for h in [4,3])
            chosen106=max(('w169','w52'),key=recent106)
            games['switch']=games[chosen106]
            picks106.append(int(chosen106[1:]))
            # One exchange maximizing common within-ticket pairs.
            def exchange107(source,target):
                label={v:i for i,g in enumerate(target) for v in g}
                ct=[Counter(label[v] for v in g) for g in source]
                best=0
                new=[set(g) for g in source]
                for i,j in combinations(range(5),2):
                    for v in sorted(source[i]):
                        for u in sorted(source[j]):
                            a,b=label[v],label[u]
                            if a==b: continue
                            gain=ct[i][b]+ct[j][a]-ct[i][a]-ct[j][b]+2
                            if gain>best:
                                best=gain
                                move=i,j,v,u
                if best:
                    i,j,v,u=move
                    new[i]=new[i]-{v}|{u}
                    new[j]=new[j]-{u}|{v}
                def shared(gs):
                    return sum(comb(len(g&h),2) for g in gs for h in target)
                assert shared(new)-shared(source)==best
                return new
            games['swap52']=exchange107(short,long)
            games['swap169']=exchange107(long,short)
            blocks=[ranking[i:i+5] for i in range(0,45,5)]
            top=sorted(range(9),key=lambda j:(-bins108[j],j))[:6]
            sets108=[ranking[:30],ranking[:25]+ranking[30:35],
                     [i for j in top for i in blocks[j]],mixed[:30],sorted(ids,key=prior.__getitem__)[:30]]
            for label108,pool108 in zip(methods108,sets108):
                take=set(pool108)
                # Replace excluded numbers in their original short-window ticket slots.
                lost=[i for i in ranking[:30] if i not in take]
                gained=[i for i in ranking[30:] if i in take]
                replace108=dict(zip(lost,gained,strict=True))
                games[label108+'_fixed']=[{replace108.get(i,i) for i in g} for g in short]
                for span108 in (52,169):
                    f108=Counter(i for row in rows[t-span108:t] for i in row)
                    games[label108+'_freq'+str(span108)]=group(sorted(take,key=lambda i:(-f108[i],i)))
                assert all(set.union(*games[label108+'_'+s])==take for s in layouts108)
            assert games['base_freq52']==games['base_fixed']==short and games['base_freq169']==long
            designs109={}
            for source109,order109 in [('base',ranking),('mix',mixed)]:
                for size109 in range(6):
                    core=set(order109[:size109])
                    step109=6-size109
                    rest109=order109[size109:size109+5*step109]
                    for history109 in [52,169]:
                        f109=Counter(i for row in rows[t-history109:t] for i in row)
                        z109=sorted(rest109,key=lambda i:(-f109[i],i))
                        opts=[core|set(z109[i:i+step109]) for i in range(0,len(z109),step109)]
                        label109=f'{source109}_{history109}_{size109}'
                        designs109[label109]=(opts,core)
            # For one ticket, swapping a lower weight for a higher one
            # gains only on draws with exactly four of the other five.
            # Greedy top six among remaining balls, then remove all six.
            chance=rare_score(games['independent'],odds)/norm
            assert 0<chance<1
            info.append([t+1,log2(M*prod(odds[i] for i in rows[t])/norm),chance,
                int(not any(set(map(frozenset,games['repack']))==set(map(frozenset,opt)) for opt in choices))])
            # Diagnostic only, after locking predictions
            grades=[grade(opt,t) for opt in choices]
            audit.append([t+1,max(x[0] for x in grades),sum(x[0]>=5 for x in grades),sum(x[2] or x[0]==6 for x in grades),int(games['joint']!=games['apart'])])
            # Compare the two original candidate pools. All choices fixed before grading.
            common=frozen[t]&set(mixed[:30])
            pool=set(ranking[:30])
            now=set(rows[t])
            hit108=[len(set(b)&now) for b in blocks]
            for key109,(opt109,c109) in designs109.items():
                scores109[key109].append(score109(opt109,c109,now,bonus[t]))
                for ticket in opt109:
                    if len(ticket&now)>=5:
                        rare109.append([t+1,key109,sorted(i+1 for i in ticket),sorted(i+1 for i in now),bonus[t]+1,sorted(i+1 for i in c109)])
            for source109,order109 in [('base',ranking),('mix',mixed)]:
                core109[source109].append([int(i in now) for i in order109[:5]])
            trace108.append([t+1,hit108,sorted(top),[len(set(u)&now) for u in sets108],[int(bonus[t] in u) for u in sets108]])
            bins108=[v+h for v,h in zip(bins108,hit108)]
            slots=[i for i,j in enumerate(ranking[:30]) if j in now]
            if len(slots)>=5:
                pair_avg=mean(matrix[i][j] for i,j in combinations(slots,2))
                pool_avg=mean(matrix[i][j] for i,j in combinations(range(30),2))
                groupStats.append([t+1,len(slots),pair_avg-pool_avg,mean(slots)+1])
                if bonus[t] in pool:
                    cases.append(dict(t=t+1,matrix=matrix,slots=slots,bonus=ranking.index(bonus[t])))
            ledger.append(dict(round=t+1,common=len(common),commonHit=len(common&now),
                pooled=len(pool&now),bonusIn=bonus[t] in pool,
                changed=games['v101']!=choices[0]))
        for key,g in games.items():results[key][t]=grade(g,t)
        if t>=700:
            for key105 in keys105:
                score105[key105]+=sum(comb(h,2) for h in results[key105][t][3])
            history105.append([t+1,int(winner105[1:]),tie5(*original105,now) if len(slots)>=5 else 0])
    update_pair(t)
    train(t)
    for j,x in enumerate(X):
        for k,v in enumerate(x):
            B[0][k]+=v*((j in rows[t] or j==bonus[t])-7/45)
            for l,u in enumerate(x):A[k][l]+=v*u
    for key in keys:counts[key].update(rows[t]);n[key]+=1
def report(start,end):
    d={}
    for key,s in results.items():
        if start-1 not in s:continue
        subset=[s[t] for t in range(start-1,end)]
        v=[sum(x[0]>=k for x in subset) for k in levels]
        d[key]=dict(atLeast=v,second=sum(x[2] for x in subset),coverage=mean(x[1] for x in subset))
    return d

prev=json.loads((base/'v10.json').read_text())['shared']
full=report(701,1256)
assert all(full[k]==v for k,v in prev.items())
for t,row in enumerate(ledger,700):
    row['best']={k:v[t][0] for k,v in results.items()}
    row['second']=[k for k,v in results.items() if v[t][2]]
    assert row['pooled']==results['v101'][t][1]
def tail(k,q):
    return 1 if k==0 else min(1,fsum(comb(556,j)*q**j*(1-q)**(556-j) for j in range(k,557)))
q5=1175/M
def test(k):
    hit=sum(x['best'][k]>=5 for x in ledger)
    return dict(count=hit,expected=556*q5,p=tail(hit,q5),zero=(1-q5)**556)
def pool_summary(key):
    a=[v[1] for t,v in results[key].items() if t>=700]
    return dict(mean=mean(a),fiveOrMore=sum(x>=5 for x in a),six=a.count(6))
def poisson_tail(ps,threshold):
    d=[1.]
    for p in ps:
        v=[0.]*(len(d)+1)
        for i,x in enumerate(d):
            v[i]+=x*(1-p);v[i+1]+=x*p
        d=v
    assert abs(sum(d)-1)<1e-10
    return dict(mean=sum(ps),tail=min(1.,sum(d[threshold:])))
def conditional(m,k):
    ways=[1]+[0]*m
    for _ in range(5):
        ways=[sum(ways[i-j]*comb(6,j) for j in range(min(k-1,i)+1)) for i in range(m+1)]
    return (comb(30,m)-ways[m])/comb(30,m)

ref=json.loads((base/'v101.json').read_text())
assert all(ref['shared'][k]==full[k] for k in ref['shared'])
assert len(groupStats)==188 and len(cases)==137
assert all(x['pooled']==results[key][x['round']-1][1] for key in ('apart','together') for x in ledger)
if '--cases' in sys.argv:
    print(json.dumps(cases,separators=(',',':')))
    sys.exit()

old=json.loads((base/'pairs102.json').read_text())
assert old['rounds']==[[x['round'],x['pooled'],int(x['bonusIn']),*[x['best'][k] for k in ('v101','together','apart')]] for x in ledger]
def compare(k,b,h):
    a=sum(x['best'][k]>=h>x['best'][b] for x in ledger)
    c=sum(x['best'][b]>=h>x['best'][k] for x in ledger)
    return [a,c,min(1,2*sum(comb(a+c,i) for i in range(min(a,c)+1))/2**(a+c))]

prior103=json.loads((base/'triples103.json').read_text())
assert prior103['audit']==[a+[x['best'][k] for k in ['v101','apart','joint','reverse','triple']] for a,x in zip(audit,ledger)]
names=['v101','apart','joint','repack','independent','random']

ref104=json.loads((base/'greedy104.json').read_text())
assert [r[4:] for r in ref104['audit']]==[[x['best'][k] for k in names] for x in ledger]
models=keys105+['descending','adaptive']
prior105=json.loads((base/'window105.json').read_text())
assert prior105['models']==models
assert [r[3:] for r in prior105['audit']]==[[x['best'][k] for k in models] for x in ledger]
models=['w52','w169','equal','short2','long2','keepS','keepL','switch']
ref106=json.loads((base/'fusion106.json').read_text())
assert ref106['audit']==[[x['round'],x['pooled']]+[x['best'][k] for k in models] for x in ledger]
extra=['swap52','swap169']

ref107=json.loads((base/'swap107.json').read_text())
assert ref107['audit']==[[x['round']]+[x['best'][k] for k in extra] for x in ledger]
assert sum(bins108)==556*6
def dist108():
    # iid fair draws, a predictable 30-number subset
    q=[comb(30,j)*comb(15,6-j)/M for j in range(7)]
    a=[1.]
    for _ in range(556):
        b=[0.]*(len(a)+6)
        for j,y in enumerate(q):
            for i,x in enumerate(a):b[i+j]+=x*y
        a=b
    assert abs(sum(a)-1)<1e-10
    return a
null=dist108()
pools={}
tests108={}
for idx,k in enumerate(methods108):
    a=[x[3][idx] for x in trace108]
    b=[x[3][0] for x in trace108]
    pools[k]=dict(total=sum(a),mean=mean(a),five=sum(v>=5 for v in a),six=a.count(6),
        half=[sum(a[:278]),sum(a[278:])],p=sum(null[sum(a):]),
        gain=sum(max(v-u,0) for v,u in zip(a,b)),loss=sum(max(u-v,0) for v,u in zip(a,b)),
        eligible=sum(v>=5 and trace108[t][4][idx] for t,v in enumerate(a)))

    for s in layouts108:
        key=k+'_'+s
        tests108[key]=dict(full=full[key],first=report(701,978)[key]['atLeast'],last=report(979,1256)[key]['atLeast'],
            paired=[compare(key,'base_'+s,h) for h in (3,4,5)],
            rare=[x['round'] for x in ledger if x['best'][key]>=5])
        assert all(results[key][i+700][1]==v for i,v in enumerate(a))
near=[x for x in ledger if max(x['best']['w52'],x['best']['w169'])==4]
assert len(near)==13 and all(min(x['best']['w52'],x['best']['w169'])<4 for x in near)
nearStats=dict(byPool=Counter(x['pooled'] for x in near),
    expectedOther=13*(1-comb(15,2)/comb(39,2)),
    rounds=[[x['round'],x['pooled']] for x in near])

ref108=json.loads((base/'pool108.json').read_text())
assert ref108['audit']==[a+[[x['best'][k] for k in tests108]] for a,x in zip(trace108,ledger)]
# Probability that at least one ticket hits h or more, conditioning on shared hits.
def fair109(c,h):
    wing=6-c
    outside=45-c-5*wing
    fail=0
    for m in range(min(h,c+1)):
        ways=[1]+[0]*6
        for _ in range(5):
            ways=[sum(ways[i-j]*comb(wing,j) for j in range(min(i,wing,h-1-m)+1)) for i in range(7)]
        fail+=comb(c,m)*sum(ways[i]*comb(outside,6-m-i) for i in range(7-m))
    return (M-fail)/M
fair={}
for c in range(6):
    # Seven drawn numbers contain a full ticket. Only c=5 allows two full tickets.
    fair[c]=[fair109(c,h) for h in levels]+[(195-(10 if c==5 else 0))/comb(45,7)]
    assert fair[c][3]==5/M
    if c<=3:assert fair[c][2]==1175/M
    if c==0:assert abs(fair[c][0]*556-65.9856894854)<1e-8
def stats109(arr):
    return [sum(x[0]>=h for x in arr) for h in levels]+[sum(x[1] for x in arr)]
summary={}
for k,a in scores109.items():
    src109,span,c=k.split('_')
    c=int(c)
    b=scores109[k[:-1]+'0']
    if c==0:
        oldkey=('base' if src109=='base' else 'mixedOnly')+'_freq'+span
        assert all(x[0]==row['best'][oldkey] for x,row in zip(a,ledger))
    paired=[]
    for h in (3,4,5):
        u=sum(x[0]>=h>y[0] for x,y in zip(a,b))
        v=sum(y[0]>=h>x[0] for x,y in zip(a,b))
        paired.append([u,v,min(1,2*sum(comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))])
    summary[k]=dict(count=stats109(a),first=stats109(a[:278]),last=stats109(a[278:]),
        p=[tail(n,q) for n,q in zip(stats109(a),fair[c])],paired=paired,
        covered=sum(x[2]>=5 for x in a),rare=[701+i for i,x in enumerate(a) if x[0]>=5])
print(json.dumps(dict(summary=summary,fair=fair,rareTickets=rare109,coreHits={k:list(map(sum,zip(*v))) for k,v in core109.items()},
    audit=[[701+i]+[v[i][0] for v in scores109.values()] for i in range(556)]),separators=(',',':')))
