from triple52 import load,key,C,np,json,Path,sha
def new(x):
    k=key(x[:,C])
    return len(np.unique(k))-len(np.unique(k[:700]))
x=load();observed=new(x)
assert observed==json.loads(Path('result_V5_52.json').read_text())['coverage']['scored_unseen']
q=1-20/14190
expected=14190*(q**700-q**1254)
a=np.array([new(np.sort(np.random.default_rng(seed).random((1254,45)).argsort(1)[:,:6],1)) for seed in range(550000,551024)])
r=dict(scope='Post-hoc descriptive comparison. Number of first occurrences in rounds 701-1254. Within-draw dependencies retained.',observed=observed,expected=expected,observed_pct=100*observed/11080,expected_pct=100*expected/11080,sim_mean=a.mean(),sim95=np.quantile(a,[.025,.975]).tolist(),script=sha('novelty52.py'))
Path('novelty_V5_52.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
