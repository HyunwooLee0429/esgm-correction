"""Example 1, Remark 1(i): number of the 16 singleton initial samples from which the eSGM misses an equilibrium,
with subproblem I keeping all solutions of (19) and keeping only maximizers of CM (18), for both orders of the
subproblems and both readings of CM (22)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from small import build, esgm_max
from knap import lrs_eq, esgm, supp

v = [[-2, 3, 2], [2, 3, 5]]; c = [[9, -7, 10], [2, 7, -10]]
X, A, B = build(v, c, [[1, 1, 1]] * 2, [1, 1]); E = lrs_eq(A, B)
miss = lambda S1, S2: any(not (supp(e[0]) <= S1 and supp(e[1]) <= S2) for e in E)
for o in ['fig1', 'concurrent']:
    for cd in ['literal', 'relaxed']:
        allsol = sum(miss(*esgm(A, B, {a}, {b}, o, cd)[:2]) for a in range(4) for b in range(4))
        maxonly = sum(miss(*esgm_max(A, B, {a}, {b}, o, cd)) for a in range(4) for b in range(4))
        print(f'{o} {cd}: singleton samples with a missed equilibrium: all solutions {allsol} of 16, maximizers only {maxonly} of 16')
