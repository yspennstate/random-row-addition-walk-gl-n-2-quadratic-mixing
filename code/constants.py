"""Checks of the numerical inequalities used for the fixed parameters of the proof.

eps = 1/1000 and delta = eps^3/16.  All checks are done in exact rational
arithmetic, with log bounds stated in the comments.
Output: data/constants.txt.  Usage: python3 code/constants.py
"""
from fractions import Fraction as Fr
import math, sys

out = []
eps = Fr(1, 1000)
delta = eps ** 3 / 16
out.append(f"eps = {eps}, delta = eps^3/16 = {delta}")
# (i) small parities form a subspace and cannot jump to balanced: 4 eps < 1/2 - 2 eps
assert 6 * eps < Fr(1, 2); out.append("6 eps < 1/2: ok")
# (ii) horizontal coefficient 1 - 4 eps - 4 sqrt(eps) > 1/2 ; sqrt(eps) < 1/31 since 31^2 < 1000
assert 31 ** 2 < 1000
assert 1 - 4 * eps - 4 * Fr(1, 31) > Fr(1, 2); out.append("1 - 4 eps - 4 sqrt(eps) > 1/2: ok (value %.6f)" % (1 - 4 * 0.001 - 4 * math.sqrt(0.001)))
# (iii) vertical coefficient 1 - 12 eps > 1/2
assert 1 - 12 * eps > Fr(1, 2); out.append("1 - 12 eps > 1/2: ok")
# (iv) bad piece: delta + 64 delta^2/eps^2 < c_eps = eps^3/8
assert delta + 64 * delta ** 2 / eps ** 2 < eps ** 3 / 8; out.append("delta + 64 delta^2/eps^2 < eps^3/8: ok")
# (v) leakage: h(delta) + 3 delta log 2 < eps^2/2, with h(delta) <= delta(log(1/delta)+1).
# 1/delta = 1.6e10 < e^24 (e^24 > 2.6e10), log 2 < 1.
# e^24 > 2.6e10 checked exactly: partial sums of the exponential series are lower bounds.
assert Fr(16 * 10 ** 9) < Fr(26 * 10 ** 9) < sum(Fr(24 ** j, math.factorial(j)) for j in range(80))
hbound = delta * (24 + 1)
assert hbound + 3 * delta < eps ** 2 / 2; out.append("h(delta) + 3 delta log 2 < eps^2/2: ok (lhs < %.3e, rhs = %.3e)" % (float(hbound + 3 * delta), float(eps ** 2 / 2)))
# (vi) L/n <= 1 for large n needs 4 delta/eps < 1
assert 4 * delta / eps < 1; out.append("4 delta / eps < 1: ok")
# (vii) prod_{i>=1} (1 - 2^-i) > 1/4 via (1/2)(3/4)(1 - sum_{i>=3} 2^-i) = 9/32
assert Fr(1, 2) * Fr(3, 4) * (1 - Fr(1, 4)) == Fr(9, 32) > Fr(1, 4)
p = 1.0
for i in range(1, 200):
    p *= 1 - 2.0 ** -i
out.append("prod (1-2^-i) = %.6f > 9/32 > 1/4: ok" % p)
# (viii) time constants in the trace bound
c1 = 3 * math.log(2) + 1.5
c2 = (1 + math.log(2)) / (2 * math.log(25 / 23))
out.append("small levels need C >= 3 log 2 + 3/2 = %.4f; negative spectrum needs C >= (1+log 2)/(2 log(25/23)) = %.4f" % (c1, c2))
# (ix) the induction needs delta * N0 >= 6
N0 = math.ceil(6 / delta)
out.append("delta * N0 >= 6 requires N0 >= %d" % N0)
text = "\n".join(out)
print(text)
with open(sys.argv[1] if len(sys.argv) > 1 else "data/constants.txt", "w") as fh:
    fh.write(text + "\n")
