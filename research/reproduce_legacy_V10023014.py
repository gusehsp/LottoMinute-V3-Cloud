"""Re-execute archived V10023016 batch using isolated throwaway DB, never parent DB."""
import argparse,contextlib,hashlib,io,json,math,runpy,shutil,sqlite3,tempfile
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(src,history,archive_report):
    archived=json.loads(Path(archive_report).read_text())
    assert sha(history)==archived['source_sha256']
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);shutil.copy2(src,d/'verify_V10023016.py');shutil.copy2(history,d/'history.csv')
        c=sqlite3.connect(d/'research.sqlite')
        c.execute('create table models(version integer primary key)')
        c.execute('insert into models values(10023010)')
        c.execute('create table verification_models(version integer primary key,result text)')
        c.execute('create table fixed(round integer primary key,tickets text,status text)')
        c.commit();c.close()
        with contextlib.redirect_stdout(io.StringIO()): ns=runpy.run_path(str(d/'verify_V10023016.py'),run_name='__main__')
        rerun=json.loads((d/'verification.json').read_text());raw=ns['p'].tolist()
        assert rerun['start']==archived['start'] and rerun['end']==archived['end']
        assert rerun['rounds']==archived['rounds'] and rerun['seeds']==archived['seeds']
        matches=[]
        for a,b in zip(archived['models'],rerun['models']):
            eq=all(math.isclose(a[k],b[k],rel_tol=1e-10,abs_tol=1e-12) if isinstance(a[k],float) else a[k]==b[k] for k in a)
            matches.append(eq)
        assert all(matches) and rerun['events']==archived['events']
        row=rerun['models'][3];p=float(raw[3]);assert row['version']==10023014 and math.isclose(row['p_bonferroni'],min(1,p*6),rel_tol=1e-12)
        return dict(classification='reused historical exploration; original batch reproducible, six-test local correction only; no confirmatory inference',source_code_sha=sha(src),source_history_sha=sha(history),archive_report_sha=sha(archive_report),rounds=rerun['rounds'],seeds=rerun['seeds'],matched_model_rows=len(matches),raw_p_values=raw,exception=row,uniform=rerun['models'][-1],local_factor=6,raw_p=p,raw_times_4261_provisional=min(1,p*4261),provisional_factor=4261,events=rerun['events'],original_db_modified=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('history');p.add_argument('report');p.add_argument('--out',required=True);a=p.parse_args()
    out=run(a.source,a.history,a.report);Path(a.out).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
