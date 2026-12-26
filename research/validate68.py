from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys
names=['uniform','pair','triple','quad','mix','fixed','rolling']
TOL=np.array([1e-10,1e-12])

def ranks(a):
    # Descending average rank for ties, 1 means highest.
    diff=a[:,:,None,:]-a[:,None,:,:]
    return 1+(diff < -TOL).sum(2)+.5*((abs(diff)<=TOL).sum(2)-1)

def select(r,kind):
    if kind=='balanced':
        return np.lexsort((np.broadcast_to(np.arange(7),r[:,:,0].shape),r[:,:,0],r.sum(2)),axis=1)[:,0]
    return r[:,:,int(kind)].argmin(1)

def analyze(z,r,kind):
    sel=select(r[:,0],kind)
    n=np.arange(len(z))
    sc=z[n,1,sel];rk=r[n,1,sel]
    first=z[n,0,sel]
    target=sc[0]
    counts=(sc[1:]>=target-TOL).sum(0)
    N=len(z)-1
    top_after=(z[:,1]>=z[:,1].max(1,keepdims=True)-TOL)
    sole=(top_after.sum(1)==1).all(1)&top_after[n,sel].all(1)
    top_both=top_after[n,sel].all(1)
    both_positive=(sc>TOL).all(1)
    return dict(selected=names[sel[0]],first_half_score=first[0].tolist(),second_half_score=target.tolist(),second_half_ranks=rk[0].tolist(),
        observed_both_top=bool(top_both[0]),observed_both_sole=bool(sole[0]),observed_both_positive=bool(both_positive[0]),
        simulated_selection_counts=np.bincount(sel[1:],minlength=7).tolist(),simulated_both_top_count=int(top_both[1:].sum()),
        simulated_both_sole_count=int(sole[1:].sum()),simulated_both_positive_count=int(both_positive[1:].sum()),
        upper_tail_counts=counts.tolist(),upper_tail_p=((counts+1)/(N+1)).tolist(),intersection_union_p=float((counts.max()+1)/(N+1)),
        joint_exceedance_count=int((sc[1:]>=target-TOL).all(1).sum()),
        simulated_same_selection_count=int((sel[1:]==sel[0]).sum()))

def run():
    for f,h in json.loads(Path('manifest67.json').read_text())['sha256'].items():assert sha(f)==h,f
    if '--reuse' in sys.argv:v=np.loadtxt('null.tmp',delimiter=',')
    else:
        buf=io.StringIO();np.savetxt(buf,data(),fmt='%d')
        subprocess.run(['g++','-O3','-march=native','split68.cpp','-o','split68'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./split68'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,16384))
    z=np.zeros((len(v),2,7,2));z[:,:,1:5]=v[:,1:17].reshape(-1,2,4,2)
    gates=v[:,17:].reshape(-1,2,2,3,2).mean(2)
    z[:,:,5:]=gates[:,:,:2]
    np.testing.assert_allclose(z.mean(1),np.load('sim67.npz')['scores'],atol=1e-11,rtol=0)
    np.testing.assert_allclose(gates[:,:,2].mean(1),np.load('sim67.npz')['literal265'],atol=1e-11,rtol=0)
    r=np.stack([ranks(z[:,j]) for j in range(2)],axis=1)
    assert np.allclose(r.sum(2),28)
    np.savez_compressed('sim68.npz',scores=z,ranks=r)
    with open('ranks68.csv','w') as out:
        w=csv.writer(out);w.writerow(['strategy','first_second_prize_relative_pct','first_expected_max_hits_delta','first_rank_second','first_rank_max','second_second_prize_relative_pct','second_expected_max_hits_delta','second_rank_second','second_rank_max'])
        for i,n in enumerate(names):w.writerow([n,*z[0,0,i],*r[0,0,i],*z[0,1,i],*r[0,1,i]])
    result=dict(version='V5.68',scope='Retrospective time split; previously examined history. This is not independent prospective validation.',train=[701,976],holdout=[977,1252],N_null=len(v)-1,seed_range=[670000,686383],reused_null_histories='V5.67',strategy_order=names,
        selection='Primary: lowest sum of first-half descending average ranks, then second-prize rank, then fixed strategy order. Freeze strategy for second half; rolling policy may update only from earlier draws. Secondary: single metric rank.',
        units=['relative second-prize probability mass change vs uniform, percent','expected maximum main-number matches over five independent tickets, difference vs uniform'],
        scores_by_strategy=z[0].tolist(),ranks_by_strategy=r[0].tolist(),primary=analyze(z,r,'balanced'),secondary_second=analyze(z,r,'0'),secondary_max=analyze(z,r,'1'),
        checks='Whole-window means for all seven strategies and literal gate matched V5.67 on real and 16384 fair histories; rank sums 28, ordered rounds. No 1255 or 1256 scoring.',
        sha256={f:sha(f) for f in ['split68.cpp','validate68.py','sim68.npz','ranks68.csv','manifest67.json']})
    Path('result_V5_68.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['primary','secondary_second','secondary_max']},indent=2))
if __name__=='__main__':run()
