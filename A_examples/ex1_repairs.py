"""Example 1, end of Section 3.3: two repairs beyond the variants of Proposition 2, run from x_LB.
(a) The two variants of Proposition 2 combined: subproblem I adds x^p not in S^p that is a weak best response among
    S^p and x^p to some mixed profile supported on S^-p; when it adds nothing, the per-player pure test adds the
    tested strategy x^p (a weak best response among S^p and x^p to some pure profile in X^-p).
(b) The per-player pure test of Proposition 2 with subproblem I of the eSGM, but adding all components of the
    tested profile (x^p, x^-p) instead of x^p only.
Both recover e_2 and e_3 in Example 1. The note makes no completeness claim for either repair."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
import numpy as np
from small import build
from knap import lrs_eq, supp, exists_eq_with
from esgm_variants import priced

v = [[-2, 3, 2], [2, 3, 5]]; c = [[9, -7, 10], [2, 7, -10]]
X, A, B = build(v, c, [[1, 1, 1]] * 2, [1, 1]); E = lrs_eq(A, B)
lab = lambda s: 'none' if sum(s) == 0 else 't%d' % (list(s).index(1) + 1)
L = [lab(s) for s in X[0]]
i0, j0 = L.index('t2'), L.index('t3')                       # x_LB = (t2, t3)
m, n = A.shape
missed = lambda S1, S2: sum(1 for e in E if not (supp(e[0]) <= S1 and supp(e[1]) <= S2))
names = lambda S: sorted(L[k] for k in S)


def pure_test(S1, S2):
    """pairs (player, strategy, tested profile) admitted by the per-player pure test"""
    out = []
    for i in range(m):
        if i not in S1:
            for j in range(n):
                if all(A[i, j] >= A[s, j] for s in S1):
                    out.append((1, i, (i, j)))
    for j in range(n):
        if j not in S2:
            for i in range(m):
                if all(B[i, j] >= B[i, s] for s in S2):
                    out.append((2, j, (i, j)))
    return out


def combined(S1, S2):
    S1, S2 = set(S1), set(S2)
    while True:
        a1 = {i for i in range(m) if i not in S1 and priced(A[:, sorted(S2)], S1, i)}
        a2 = {j for j in range(n) if j not in S2 and priced(B.T[:, sorted(S1)], S2, j)}
        if not (a1 or a2):
            for p, k, _ in pure_test(S1, S2):
                (a1 if p == 1 else a2).add(k)
        if not (a1 or a2):
            return S1, S2
        S1 |= a1; S2 |= a2


def pure_test_all_components(S1, S2):
    S1, S2 = set(S1), set(S2)
    while True:
        a1 = {i for i in range(m) if i not in S1 and exists_eq_with(A, B, S1, S2, row=i)}
        a2 = {j for j in range(n) if j not in S2 and exists_eq_with(A, B, S1, S2, col=j)}
        if not (a1 or a2):
            for _, _, (i, j) in pure_test(S1, S2):
                if i not in S1: a1.add(i)
                if j not in S2: a2.add(j)
        if not (a1 or a2):
            return S1, S2
        S1 |= a1; S2 |= a2


for name, f in (("(a) variants of Proposition 2 combined", combined),
                ("(b) per-player pure test adding all components", pure_test_all_components)):
    S1, S2 = f({i0}, {j0})
    print(name, ": missed", missed(S1, S2), "of", len(E), "| final", names(S1), names(S2))
