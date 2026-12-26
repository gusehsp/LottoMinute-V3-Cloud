from v517_register_1256 import portfolio,weights,control,validate_registration,registration_hash,Path,datetime,timezone,json,hashlib,csv
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def run():
    dst=Path('round_1257.json')
    if dst.exists():raise FileExistsError(dst)
    files=['history_1254.csv','verified_draw_1255.csv','verified_draw_1256.csv']
    assert [digest(f) for f in files]==['d147ca0a56c6d01b12537c554696929038c1fb6134f00a05a3fa4ca93fa53948','a38424e0512297ada9931424cdce6524b9214ff381850ffa799b64a40f196fb7','4ecb54b882cfe8b92d9c24205b1ec40b26b577bc7a6742bf40c11f1a956110c4']
    rows=sorted((int(x[0].replace(',','')),list(map(int,x[1:8]))) for x in list(csv.reader(open(files[0],encoding='utf-8-sig')))[1:] if x)
    for f in files[1:]:
        x=list(csv.reader(open(f)))[1]
        rows.append((int(x[0]),list(map(int,x[2:]))))
    assert [i for i,x in rows]==list(range(1,1257))
    assert all(len(set(x))==len(x)==7 and min(x)>0 and max(x)<=45 for i,x in rows)
    history=[tuple(n-1 for n in x[:6]) for i,x in rows]
    prev=json.loads(Path('round_1256.json').read_text())
    validate_registration(prev)
    assert weights(history[:-1])['repeat_transition']==prev['model_weights']
    w=weights(history)['repeat_transition']
    s=125720261226
    r=dict(schema=1,round=1257,history_through_round=1256,draw_date_kst='2027-01-02',registered_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),freeze_deadline_utc='2027-01-02T00:00:00Z',settlement_not_before_utc='2027-01-02T12:30:00Z',source_sha256={f:digest(f) for f in files+['register71.py','v517_register_1256.py','v517_predictive_likelihood.py','prospective_eval.py']},research_provenance=prev['research_provenance'],research_seed=s,research=portfolio(w,s),control_seed=s+1,control=control(s+1),control_method=prev['control_method'],model_weights=w,virtual_only=True,spend_krw=0,status=prev['status'],analysis_plan=prev['analysis_plan'])
    r['registration_sha256']=registration_hash(r)
    validate_registration(r)
    with dst.open('x') as out:json.dump(r,out,indent=2);out.write('\n')
    print(r['registration_sha256'],r['registered_at_utc'])
if __name__=='__main__':run()
