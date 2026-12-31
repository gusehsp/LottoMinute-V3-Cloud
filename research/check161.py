"""Independent check: condition on #hits and enumerate positions by hypergeometric counts."""
from math import comb,fsum
from offset161 import sensitivity,check,FAIR
s=sensitivity()
# For k successes, require at least 1 early, at least 2 late.
# At k=7 only schedules hitting the incumbent event pass; at k>=8 either can pass.
def share(k):
    if k<7:
        return 0.
    if k==7:
        return (comb(553,6)-comb(277,6)-comb(276,6))/comb(554,7)
    return 1-(comb(277,k)+comb(277,k-1)*277+comb(277,k))/comb(554,k)
def prob(p):
    return fsum(share(k)*comb(554,k)*p**k*(1-p)**(554-k) for k in range(7,555))
for key,values in s['power'].items():
    check(abs(prob(float(key)*FAIR)-values[1])<1e-9)
check(abs(prob(s['multiplier80'][1]*FAIR)-.8)<.00001)
print("Full selection power verified by conditioning on total hits.")
