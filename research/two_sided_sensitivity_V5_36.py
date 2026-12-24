"""Exploratory follow-up: two-sided inclusive rank min-p calibration."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
P=Path(sys.argv[1] if len(sys.argv)>1 else '.')
z=np.load(P/'null_stats_V5_36.npz');X=np.vstack([z['observed_stats'],z['null_stats']]);n=len(X)
up=rankdata(-X,axis=0,method='max')/n
lo=rankdata(X,axis=0,method='max')/n
both=np.minimum(1,2*np.minimum(up,lo))
# Combine prior upper-tail and new two-tail diagnostics for sensitivity across both.
allp=np.hstack([up,both]);mins=allp.min(1);g=float((mins<=mins[0]).sum()/n)
ix=int(np.argmin(allp[0]));name=str(z['stat_names'][ix%X.shape[1]])
p2=both.min(1);two_g=float((p2<=p2[0]).sum()/n)
out={'scope':'post-primary exploratory two-sided sensitivity; joint prior upper+two-sided rank correction over 30 columns; not independent confirmation','input_npz_sha256':hashlib.sha256((P/'null_stats_V5_36.npz').read_bytes()).hexdigest(),'two_sided_min_raw_p':float(both[0].min()),'two_sided_global_p':two_g,'combined_global_p':g,'combined_min_raw_p':float(allp[0].min()),'combined_most_extreme':name,'combined_tail':'upper' if ix<X.shape[1] else 'two_sided','statistic_details':{str(k):{'lower_tail':float(lo[0,j]),'upper_tail':float(up[0,j]),'two_sided_raw':float(both[0,j]),'combined_familywise_adjusted_two_sided':float((mins<=both[0,j]).sum()/n)} for j,k in enumerate(z['stat_names'])}}
(P/'two_sided_V5_36.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:out[k] for k in ['two_sided_min_raw_p','two_sided_global_p','combined_global_p','combined_min_raw_p','combined_most_extreme','combined_tail']},indent=2))
