"""Read-only audit of documented significance fields in a recovered research DB.
Counts recorded numeric fields, not independent hypotheses. No new draw forecasts.
"""
import argparse, collections, csv, hashlib, json, math, sqlite3
from pathlib import Path

RAW={'p','p_raw','sign_p','descriptive_sign_p'}
ADJ={'p_bonferroni','p_adjusted','p_vs_diversity_adjusted','p_adjusted_provisional','adjusted','adjusted_provisional','provisional_adjusted','adjusted_p','provisional_adjusted_p','descriptive_adjusted_p'}
FACTOR={'correction_provisional','provisional_test_count'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def numbers(x,path=''):
    if isinstance(x,(int,float)) and not isinstance(x,bool):yield path,float(x)
    elif isinstance(x,list):
        for i,v in enumerate(x):yield from numbers(v,path+'/'+str(i))
def walk(d,path=''):
    if isinstance(d,dict):
        yield path,d
        for k,v in d.items():yield from walk(v,path+'/'+k)
    elif isinstance(d,list):
        for i,v in enumerate(d):yield from walk(v,path+'/'+str(i))
def audit(db,external):
    c=sqlite3.connect(f'{Path(db).resolve().as_uri()}?mode=ro',uri=True)
    assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
    versions=[v for v, in c.execute('select version from models union select version from verification_models order by version')]
    assert versions==list(range(10020001,10023439))
    records=[(str(v),json.loads(s),'archive_db') for v,s in c.execute('select version,result from verification_models order by version')]
    for p in external:
        r=json.loads(Path(p).read_text());records.append((str(r['version']),r,'separate_audit'))
    ledger=[];pairs=[];mismatches=[];explicit_factors=[];profiles={}
    for version,r,origin in records:
        raw_count=adj_count=0
        root_f=[r[k] for k in FACTOR if isinstance(r.get(k),(int,float)) and r[k]>=1]
        for path,d in walk(r):
            fields={k:list(numbers(v)) for k,v in d.items() if k in RAW|ADJ}
            factors=[d[k] for k in FACTOR if isinstance(d.get(k),(int,float)) and d[k]>=1]
            factors=factors or root_f
            for k in sorted(FACTOR):
                if isinstance(d.get(k),(int,float)):explicit_factors.append(dict(version=version,path=path+'/'+k,value=d[k]))
            for key,vals in fields.items():
                for i,p in vals:
                    assert math.isfinite(p) and 0<=p<=1,(version,path,key,p)
                    kind='raw' if key in RAW else 'adjusted'
                    ledger.append(dict(version=version,origin=origin,kind=kind,field=path+'/'+key+i,value=p))
                    raw_count+=kind=='raw';adj_count+=kind=='adjusted'
            raw=[k for k in fields if k in RAW and fields[k]]
            adj=[k for k in fields if k in ADJ and fields[k]]
            # Only unambiguous aligned fields and a single documented factor.
            if len(raw)==len(adj)==1 and len(set(factors))==1 and factors:
                rk,ak=raw[0],adj[0]
                if len(fields[rk])==len(fields[ak]):
                    for (ri,p),(ai,a) in zip(fields[rk],fields[ak]):
                        if ri!=ai:continue
                        expected=min(1,p*factors[0]);ok=math.isclose(a,expected,rel_tol=1e-8,abs_tol=1e-10)
                        x=dict(version=version,path=path,raw_field=rk+ri,adjusted_field=ak+ai,raw=p,adjusted=a,factor=factors[0],expected=expected,consistent=ok);pairs.append(x)
                        if not ok:mismatches.append(x)
        profiles[version]=dict(raw=raw_count,adjusted=adj_count)
    raw=[z for z in ledger if z['kind']=='raw'];adj=[z for z in ledger if z['kind']=='adjusted']
    legacy=c.execute('select count(*),sum(case when test>baseline then 1 else 0 end),sum(second_plus),sum(five) from models').fetchone()
    legacy_hits=[dict(version=v,four=f,five=h,second_plus=s,tickets=t) for v,f,h,s,t in c.execute('select version,four,five,second_plus,tickets from models where second_plus>0')]
    hit_rows={t:c.execute(f'select count(*) from {t}').fetchone()[0] for t in ('hits','events')}
    archive_only=[p for v,p in profiles.items() if v.isdigit()]
    counts=dict(legacy_records=legacy[0],verification_db_records=len(archive_only),unique_contiguous_version_records=len(versions),external_audits=len(external),records_with_raw=sum(x['raw']>0 for x in profiles.values()),records_with_adjusted=sum(x['adjusted']>0 for x in profiles.values()),records_with_adjusted_no_raw=sum(x['adjusted']>0 and not x['raw'] for x in profiles.values()),records_with_neither=sum(not x['adjusted'] and not x['raw'] for x in profiles.values()),raw_numeric_fields=len(raw),adjusted_numeric_fields=len(adj),raw_below_005=sum(x['value']<.05 for x in raw),adjusted_below_005=sum(x['value']<.05 for x in adj),explicit_factor_fields=len(explicit_factors),arithmetic_pairs_checked=len(pairs),arithmetic_mismatches=len(mismatches))
    out=dict(version='V5.23',classification='archive evidence audit; not independent hypothesis count or prospective validation',source_db_sha=sha(db),source_external_shas={Path(p).name:sha(p) for p in external},code_sha=sha(__file__),counts=counts,raw_min=min(raw,key=lambda x:x['value']),adjusted_min=min(adj,key=lambda x:x['value']),raw_fields_per_key=dict(collections.Counter(x['field'].split('/')[-1] if not x['field'].split('/')[-1].isdigit() else x['field'].split('/')[-2] for x in raw)),factor_range=[min(x['value'] for x in explicit_factors),max(x['value'] for x in explicit_factors)],legacy_test_above_baseline_rows=legacy[1],legacy_five_counts=legacy[3],legacy_recorded_second_plus_counts=legacy[2],legacy_second_plus_rows=legacy_hits,legacy_hit_event_table_rows=hit_rows,limitations=['Numeric p-value field counts not independent tests; duplicated metrics or repeated model runs possible. Some legacy records have adjusted values without raw values.','Reported historical rank counts cannot be reconstructed as unique tickets without event-level records.','Latest reported V10023443 not recovered; audit covers durable V10023438 DB and explicitly linked V5.20–V5.22 summaries.','Repeated historical intervals and post-hoc model choices invalidate confirmatory interpretation.'],arithmetic_mismatch_details=mismatches)
    return out,ledger,pairs,explicit_factors
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('db');p.add_argument('external',nargs='+');p.add_argument('--out',required=True);a=p.parse_args()
    out,ledger,pairs,factors=audit(a.db,a.external);dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    (dest/'result_V5_23.json').write_text(json.dumps(out,indent=2)+'\n')
    for name,rows in [('p_value_ledger.csv',ledger),('correction_arithmetic.csv',pairs),('reported_correction_counts.csv',factors)]:
        if rows:
            with (dest/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(out,indent=2))
