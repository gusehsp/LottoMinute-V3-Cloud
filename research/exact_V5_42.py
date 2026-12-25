from joint_V5_42 import *
def exact(N,k,main,bonus):
    # Anchor category: main, bonus, or other. Fill k-1 of N-1 uniformly.
    result=np.zeros(6)
    for mass,a,b in [(main,1,0),(bonus,0,1),(1-main-bonus,0,0)]:
        for j in range(k):
            for v in range(2-b):
                rem=k-1-j-v
                if rem<0:continue
                w=comb(k-a,j)*comb(1-b,v)*comb(N-k-2+a+b,rem)/comb(N-1,k-1)
                m=j+a;u=b+v
                result+=mass*w*np.array([m,m>=k-2,m>=k-1,m==k-2 and u,m==k-1 and u,m==k])
    return result
def run():
    q=np.arange(1,10)/45
    for subset in combinations(range(9),6):
        b=next(i for i in range(9) if i not in subset)
        direct=np.zeros(6)
        for ticket in combinations(range(9),6):
            m=len(set(ticket)&set(subset));u=int(b in ticket)
            direct+=q[list(ticket)].sum()/comb(8,5)*np.array([m,m>=4,m>=5,m==4 and u,m==5 and u,m==6])
        np.testing.assert_allclose(direct,exact(9,6,q[list(subset)].sum(),q[b]),atol=1e-13)
    with open('history_1254.csv',encoding='utf-8-sig') as f:
        h=np.array(sorted([[int(r[0].replace(',',''))]+list(map(int,r[1:8])) for r in list(csv.reader(f))[1:] if r]))[699:,1:]-1
    u=exact(45,6,6/45,1/45)
    p=np.array([exact(45,6,row[x[:6]].sum(),row[x[6]]) for row,x in zip(.9/45+.1*signals(h[:-1]),h[1:])])
    delta=p-u
    np.testing.assert_allclose(p[:,0],(.9/45+.1*signals(h[:-1]))[np.arange(554)[:,None],h[1:,:6]].sum(1)*39/44+30/44)
    r=dict(exact_script=sha(__file__),source=sha('joint_V5_42.py'),history=sha('history_1254.csv'),columns=['mean','ge4','ge5','four_bonus','second','first'],model=p.mean(0).tolist(),uniform=u.tolist(),difference=delta.mean(0).tolist(),block95=bootstrap(delta),checks='84 outcomes x 84 tickets enumeration and 554 independent mean formulas',scope='Conditional expectations given historical outcomes. Per ticket, before random sampling. Not realized hits.')
    Path('expected_V5_42.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
