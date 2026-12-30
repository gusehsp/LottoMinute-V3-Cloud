import targets111 as m
from unittest.mock import patch
import json
from pathlib import Path
from datetime import datetime,timezone
a=[set(range(i,i+6)) for i in range(1,31,6)]
for key,v in m.analyze(a,a).items():
    assert v['both']==v['perArm'] and v['researchLeadTieTrail']==[0,v['perArm'],0]
b=[g.copy() for g in a]
b[0].remove(1)
b[0].add(31)
assert m.analyze(a,b)['top2']['both']==(4*39+1)*7
mock={'rows':[{'round':9999,'top2':[1,0]}],'pending':None}
def sample(second):
    return dict(first=0,second=int(second),at_least_five=1,at_least_four=1,max_main_matches=5)
s=dict(research=sample(True),control=sample(False))
with patch.object(m,'monitor',return_value=mock),patch.object(Path,'read_text',side_effect=lambda **kw:json.dumps(s)):
    result=m.run(Path('dummy'),datetime.now(timezone.utc))
    assert result['settled']==[[9999,[1,1,1,5],[0,1,1,5]]]
    s['research']['max_main_matches']=4
    try:m.run(Path('dummy'),datetime.now(timezone.utc))
    except ValueError:pass
    else:raise AssertionError
print('pass')
