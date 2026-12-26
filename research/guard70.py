from validate68 import ranks,select,names,TOL
from online69 import compare
from reverse59 import Path,sha,np,json,csv

def guard(past):
    # past shape [history,2,7,2]. Both indicators must be >0 in both blocks.
    eligible=(past>TOL).all(axis=(1,3))
    r=ranks(past.mean(1))
    # balanced rank (sum of two endpoint ranks), then second-prize rank,
    # fixed ordering. Exclude noneligible; if none, choose uniform (0).
    ids=np.broadcast_to(np.arange(7),r[:,:,0].shape)
    order=np.lexsort((ids,r[:,:,0],np.where(eligible,r.sum(2),100.)),axis=1)
    chosen=np.where(eligible.any(1),order[:,0],0)
    assert (eligible[np.arange(len(chosen)),chosen] | ~eligible.any(1)).all()
    return chosen,eligible

def run():
    for f,h in json.loads(Path('manifest69.json').read_text())['sha256'].items():assert sha(f)==h,f
    a=np.load('sim69.npz');z=a['scores'];old=a['chosen'][:,1:];assert z.shape==(32769,4,7,2)
    # Check all scores and original choice against parent archives.
    np.testing.assert_allclose(z[:16385].reshape(-1,2,2,7,2).mean(2),np.load('sim68.npz')['scores'],atol=1e-11,rtol=0)
    for j in range(2):np.testing.assert_array_equal(old[:,j],select(ranks(z[:,j+1]),'balanced'))
    cc=[];ee=[]
    for j in range(2,4):
        c,e=guard(z[:,j-2:j]);cc.append(c);ee.append(e)
        # Changing the target block cannot change the input or choice.
        zz=z.copy();zz[:,j:]=0
        np.testing.assert_array_equal(c,guard(zz[:,j-2:j])[0])
    chosen=np.stack(cc,1);eligible=np.stack(ee,1)
    rr=np.arange(len(z))[:,None];tt=np.arange(2,4)[None,:]
    selected=z[rr,tt,chosen];prior=z[rr,tt,old]
    np.testing.assert_allclose(prior,a['selected'][:,1:],atol=1e-12,rtol=0)
    score=selected.mean(1);old_score=prior.mean(1)
    comp={}
    for key,d in [('uniform',score),('previous_policy',score-old_score),('fixed',score-z[:,2:,5].mean(1)),('rolling',score-z[:,2:,6].mean(1))]:
        comp[key]={p:compare(d[lo:hi],d[0]) for p,lo,hi in [('all',1,32769),('V569_first',1,16385),('V569_second',16385,32769)]}
    active=chosen[1:]!=0
    active_count=active.sum(1)
    successes=(selected[1:]>TOL).all(2)
    old_success=(prior[1:]>TOL).all(2)
    activity=dict(block_active_count=active.sum(0).tolist(),history_active_count=np.bincount(active_count,minlength=3).tolist(),
        count_active_blocks=int(active.sum()),count_positive_both_active_blocks=int((active&successes).sum()),
        active_mean_score=selected[1:][active].mean(0).tolist(),
        old_active_count=int((old[1:]!=0).sum()),old_positive_both_active_blocks=int(((old[1:]!=0)&old_success).sum()),
        selection_count_by_block=np.stack([np.bincount(chosen[1:,i],minlength=7) for i in range(2)]).tolist(),
        eligibility_count_by_block=eligible[1:].sum(0).tolist())
    with open('guard70.csv','w') as out:
        w=csv.writer(out);w.writerow(['test_start','test_end','strategy','eligible','selected','V5.69_selected','second_relative_pct','max_hit_delta'])
        for j in range(2):
            for k,n in enumerate(names):w.writerow([977+138*j,1114+138*j,n,int(eligible[0,j,k]),int(chosen[0,j]==k),int(old[0,j]==k),*z[0,j+2,k]])
    np.savez_compressed('guard70.npz',chosen=chosen,eligible=eligible,selected=selected,prior=prior)
    result=dict(version='V5.70',scope='Retrospective only; previously examined real history and reused V5.69 simulated histories. No prospective evidence.',
        evaluation=[977,1252],n_eval=276,N_null=32768,seed_ranges={'reused':[670000,702767]},strategy_order=names,
        rule='Eligible nonuniform strategy has each endpoint strictly above uniform in both prior 138-round blocks, with V5.68 numeric tolerances. Among eligible, select balanced ranks on pooled prior 276 scores, then second-prize rank, then fixed order; if none, uniform. Freeze identity for next 138 rounds.',
        observed_eligible=eligible[0].tolist(),observed_chosen=[names[x] for x in chosen[0]],observed_v569_chosen=[names[x] for x in old[0]],observed_scores=selected[0].tolist(),
        observed_score=score[0].tolist(),observed_v569_score=old_score[0].tolist(),activity=activity,comparisons=comp,
        checks='All parent manifest hashes verified; prior V5.68 half means and V5.69 selection/selected scores match; target-block modification does not affect choice. 1255/1256 not scored.',
        sha256={f:sha(f) for f in ['guard70.py','guard70.csv','guard70.npz','manifest69.json','sim69.npz']})
    Path('result_V5_70.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['observed_chosen','observed_v569_chosen','observed_score','observed_v569_score','activity','comparisons']},indent=2))
if __name__=='__main__':run()
