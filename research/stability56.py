from fair55 import fast,load,Path,sha,json,np,csv,comb
def stats(d):
    s=np.sort(d);n=len(d)
    return np.array([d.mean(),*(s[:-k].mean() for k in (1,5,10,28)),*(s[k:-k].mean() for k in (1,5,10,28)),np.median(d),d[277:].mean()-d[:277].mean(),np.ptp([a.mean() for a in np.array_split(d,4)])])
def run():
    for f,h in json.loads(Path('manifest55.json').read_text())['sha256'].items():assert sha(f)==h
    a=sorted((int(r[0].replace(',','')),int(r[7])-1) for r in list(csv.reader(open('history_1254.csv',encoding='utf-8-sig')))[1:] if r)
    x=np.c_[load(),[v for _,v in a]]
    old=np.loadtxt('rounds55.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(fast(x),old[:,1:5],atol=1e-13,rtol=0)
    d=(old[:,3]-1)*100;score=stats(d)
    loo=(d.sum()-d)/553
    rank=np.argsort(-d,kind='stable')
    prior=(1<<x[:,:6]).sum(1)
    columns=[]
    for i in rank:
        t=i+700
        m=np.bitwise_count(prior[:t]&prior[t])
        b=(prior[:t]>>x[t,6])&1
        main=sum(2*comb(int(z),4) for z in m if z>=4)
        bonus=sum(3*comb(int(z),3) for z in m[b==1] if z>=3)
        np.testing.assert_allclose(-10+10*comb(45,6)*(main+bonus)/(6*t*15*comb(41,2)),d[i],atol=1e-11)
        columns.append([int(i+701),d[i],loo[i],main,bonus])
    with open('influence56.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['round','relative_pct','leave_out_mean_pct','main_only_weighted_count','with_bonus_weighted_count']);w.writerows(columns)
    null=[];prev=np.loadtxt('fullnull55.csv',delimiter=',',skiprows=1)
    for j,seed in enumerate(range(555000,556024)):
        y=np.random.default_rng(seed).random((1254,45)).argsort(1)[:,:7]
        z=fast(y);np.testing.assert_allclose(z.mean(0)-1,prev[j],atol=1e-13,rtol=0)
        null.append(stats(100*(z[:,2]-1)))
    null=np.array(null)
    keys=['mean','top1','top5','top10','top28','both1','both5','both10','both28','median','half_shift','quarter_range']
    np.savetxt('null56.csv',null,delimiter=',',header=','.join(keys),comments='')
    r=dict(version='V5.56',scope='Post hoc quad only. V5.55 701-1254, relative mass percent. Delete scores only, no retraining. Same trimming in each simulation.',positive=int(sum(d>0)),loo=[loo.min(),loo.max()],top=columns[:5],sign_flip=int(np.flatnonzero(d.sum()-np.cumsum(d[rank])<=0)[0]+1),quarters=[[int(u[0]+701),int(u[-1]+701),d[u].mean()] for u in np.array_split(np.arange(len(d)),4)],metrics={k:[score[i],*np.quantile(null[:,i],[.025,.975])] for i,k in enumerate(keys)},columns=['observed','fair_p025','fair_p975'],checks='All 554 scores reconstructed, all 1024 fair histories matched, identical trimming.',sha256={f:sha(f) for f in ['stability56.py','manifest55.json','influence56.csv','null56.csv']})
    Path('result_V5_56.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':run()
