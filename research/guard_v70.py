"""Read-only local checkpoint checks. Never creates a settlement."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json
from prospective_eval import validate_registration
def gate(now,already_scored,opening):
    if already_scored:return 'read_only'
    if now<opening:return 'too_early'
    return 'verify_official_result_first'
def check():
    raw=Path('round_1257.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='0c282c01a0519256b72aee275e00d610a1e97842289b25d094c52fc6cfa55fbb':
        raise ValueError('Registered file changed')
    r=json.loads(raw)
    validate_registration(r)
    for f,h in r['source_sha256'].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise ValueError(f)
    start=datetime.fromisoformat(r['settlement_not_before_utc'].replace('Z','+00:00'))
    assert gate(start-timedelta(seconds=1),False,start)=='too_early'
    assert gate(start,False,start)=='verify_official_result_first'
    assert gate(start,True,start)=='read_only'
    print(gate(datetime.now(timezone.utc),Path('settlement_1257.json').exists(),start))
if __name__=='__main__':check()
