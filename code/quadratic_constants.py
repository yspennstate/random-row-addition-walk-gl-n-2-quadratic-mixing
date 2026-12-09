"""Checks selected rational inequalities for one explicit parameter choice (eps=1e-3, delta=1e-12, N0=1e18, C=1e22); not a complete certificate.

Output: data/quadratic_constants.txt.  Usage: python3 code/quadratic_constants.py > data/quadratic_constants.txt
"""
from fractions import Fraction as F
from math import factorial, isqrt

eps=F(1,1000)
delta=F(1,10**12)
base=10**18
C=10**22
root=isqrt(base)
assert root**2==base
# log(base)<42, log(1/delta)<28, log 2<1, pi/2<2.
# These follow from log(10)<7/3 and log 2<1.
assert sum(F(7,3)**j/factorial(j) for j in range(10))>10
assert delta*base>=6
ratio=(1-eps**2/2+F(2,root))/(1-F(1,base))
bad_potential=(eps/2)*(1-ratio)
assert bad_potential>=F(2,10**10)
max_L_over_n=4/eps*(delta+F(420,base))
assert max_L_over_n<F(5,10**9)
# e^x-1 <= 2x at x<=1/2; bad witness loss probability <= n^-10.
assert bad_potential*(1-F(1,base**10))-F(3,base**10)-2*max_L_over_n**2>delta
localization_cost=F(2,1)/(eps**2*base)
assert localization_cost<F(1,100)
# s/n <=4eps: bound sqrt(4eps+1/n) by 1/15.
assert 4*eps+F(1,base)<F(1,15**2)
assert 1-(4*eps+F(2,15))/(1-F(1,base))>F(4,5)
assert 1-(12*eps+F(2,base))/(1-F(1,base))>F(9,10)
# h(delta) <= delta*(log(1/delta)+1).
assert delta*(28+1+3)<eps**2/2
assert eps**2*base/3>100
assert delta<F(1,6)*eps**2
# Quantitative Kassabov estimate Var <= 4(31 sqrt(n)+700)^2 E_P, as stated in Ben-Hamou [BH25, Section 3].
assert 4*(31*root+700)**2<C
assert F(1,C)<delta/6
print("all asserted rational inequalities hold (not a complete proof; see Open problem 4)")
print("epsilon",eps,"delta",delta,"N0",base)
print("bad_witness_energy_over_n_lower",f"{float(bad_potential):.11g}")
print("upper_bound_L_over_n",f"{float(max_L_over_n):.11g}")
print("localization_energy_loss_upper",f"{float(localization_cost):.11g}")
print("uniform_large_level_gap_lower",F(1,C))
print("candidate_C_for_quadratic_bound_not_proved",C)
