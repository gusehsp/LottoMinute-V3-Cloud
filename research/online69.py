from validate68 import ranks,select,names,TOL
from reverse59 import data,Path,sha,np,json,csv,subprocess,io,sys

def compare(x,observed):
    n=len(x);c=(x>=observed-TOL).sum(0)
    p=(c+1)/(n+1)
    return dict(N=n,observed=observed.tolist(),upper_tail_counts=c.tolist(),p=p.tolist(),intersection_union_p=float(p.max()),positive_both_count=int((x>TOL).all(1).sum()),means=x.mean(0).tolist())

def run():
    for f,h in json.loads(Path('manifest68.json').read_text())['sha256'].items():assert sha(f)==h,f
    if '--reuse' in sys.argv:v=np.loadtxt('null.tmp',delimiter=',')
    else:
        buf=io.StringIO();np.savetxt(buf,data(),fmt='%d')
        subprocess.run(['g++','-O3','-march=native','online69.cpp','-o','online69'],check=True)
        v=np.loadtxt(io.StringIO(subprocess.check_output(['./online69'],input=buf.getvalue(),text=True)),delimiter=',')
    np.testing.assert_array_equal(v[:,0],np.arange(-1,32768))
    z=np.zeros((len(v),4,7,2));z[:,:,1:5]=v[:,1:33].reshape(-1,4,4,2)
    gates=v[:,33:].reshape(-1,4,3,2);z[:,:,5:]=gates[:,:,:2]
    np.testing.assert_allclose(z[:16385].reshape(-1,2,2,7,2).mean(2),np.load('sim68.npz')['scores'],atol=1e-11,rtol=0)
    np.testing.assert_allclose(gates[:16385,:,2].mean(1),np.load('sim67.npz')['literal265'],atol=1e-11,rtol=0)
    r=np.stack([ranks(z[:,j]) for j in range(4)],axis=1)
    assert np.allclose(r.sum(2),28)
    chosen=np.stack([select(r[:,j],'balanced') for j in range(3)],1)
    ii=np.arange(len(v))[:,None];jj=np.arange(1,4)[None,:]
    selected=z[ii,jj,chosen];selected_rank=r[ii,jj,chosen]
    baseline=z[:,1:].mean(1);score=selected.mean(1)
    comparisons={}
    for k in [0,5,6]:
        d=score-baseline[:,k]
        comparisons[names[k]]={part:compare(d[slice(lo,hi)],d[0]) for part,lo,hi in [('all',1,32769),('reused',1,16385),('fresh',16385,32769)]}
    np.savez_compressed('sim69.npz',scores=z,chosen=chosen,selected=selected)
    with open('blocks69.csv','w') as out:
        w=csv.writer(out);w.writerow(['block_start','block_end','strategy','second_relative_pct','max_hit_delta','rank_second','rank_max','current_selected'])
        for j in range(4):
            for k,n in enumerate(names):w.writerow([701+138*j,838+138*j,n,*z[0,j,k],*r[0,j,k],int(j>0 and chosen[0,j-1]==k)])
    result=dict(version='V5.69',scope='Retrospective time-ordered, previously examined outcomes. Not independent future validation.',
        blocks=[[701+138*j,838+138*j] for j in range(4)],evaluation=[839,1252],n_eval=414,
        strategy_order=names,selection='For each evaluation block, choose lowest sum of ranks from immediately preceding 138-round block, ties next by second-prize rank, then fixed strategy order. Freeze identity for next block, internal rolling policy uses only prior data.',
        metrics=['relative second-prize probability mass vs uniform (%)','expected maximum main matches over five independent tickets (delta)'],
        seed_ranges={'reused':[670000,686383],'fresh':[686384,702767]},N_null=32768,
        observed_chosen=[names[k] for k in chosen[0]],observed_selected_block_scores=selected[0].tolist(),observed_selected_block_ranks=selected_rank[0].tolist(),
        observed_block_scores=z[0].tolist(),observed_aggregate=score[0].tolist(),observed_static_strategy_averages=baseline[0].tolist(),
        comparisons=comparisons,selection_counts=np.stack([np.bincount(chosen[1:,j],minlength=7) for j in range(3)]).tolist(),
        checks='Prior half means matched all seven V5.68 real and first 16384 simulations; literal gate matched V5.67; ranks sum to 28. 1255/1256 not scored.',
        sha256={f:sha(f) for f in ['online69.cpp','online69.py','sim69.npz','blocks69.csv','manifest68.json']})
    Path('result_V5_69.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['observed_chosen','observed_selected_block_scores','observed_selected_block_ranks','observed_aggregate','observed_static_strategy_averages','comparisons']},indent=2))
if __name__=='__main__':run()
