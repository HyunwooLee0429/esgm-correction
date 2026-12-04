"""eSGM of Croenert & Minner (2024) on their own knapsack IPG (Section 3.1), degeneracy-robust.

Knapsack game (CM (48)-(51)), n = 2:
  Pi^p(x^p, x^q) = sum_i v^p_i x^p_i + sum_i c^{pq}_i x^p_i x^q_i,  sum_i w^p_i x^p_i <= W^p,  x^p binary
  v, c ~ U{-100..100}, w ~ U{0..100}, W^p = (m/11) sum_i w^p_i, m in {0..9}.
Initialization x_LB (CM Section 2.2.1 and 3): each player's optimum when competitors play 0.

The game is degenerate by construction (an item with zero net coefficient creates ties), so:
  - full-game equilibria: all extreme equilibria in exact rational arithmetic (exact_ne.py, which
    replaces the lrsnash wrapper of the original version and gives the same output);
  - subproblem I (most permissive): add x not in S^p if SOME equilibrium w of the sampled game
    (not only extreme ones) has Pi^p(x, w^-p) >= Pi^p(w); decided exactly by a MIP-Nash-type MILP;
  - subproblem II: all pure profiles satisfying CM (21) and (22) (literal or relaxed reading);
  - order 'fig1' (II only if I is empty) or 'concurrent'.
A run MISSES an equilibrium iff some extreme equilibrium of the full game has a support not contained
in the final sample (then it is not an equilibrium of the final sampled game, so it is not returned).
"""
import itertools
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

from exact_ne import extreme_equilibria, lrs_eq   # noqa: F401  (lrs_eq: name used by the scripts)


def instance(I, m, rng):
    v = rng.integers(-100, 101, size=(2, I)); c = rng.integers(-100, 101, size=(2, I))
    w = rng.integers(0, 101, size=(2, I)); W = m / 11 * w.sum(axis=1)
    return v, c, w, W


def strategies(w, W):
    I = len(w)
    return [np.array(s) for s in itertools.product([0, 1], repeat=I) if np.dot(w, s) <= W + 1e-9]


def matrices(v, c, X1, X2):
    A = np.array([[v[0] @ x + c[0] @ (x * y) for y in X2] for x in X1], dtype=float)
    B = np.array([[v[1] @ y + c[1] @ (x * y) for y in X2] for x in X1], dtype=float)
    return A, B


def supp(z):
    return {i for i, a in enumerate(z) if a != 0}


def exists_eq_with(A, B, S1, S2, row=None, col=None):
    """MILP: is there an equilibrium (phi1, phi2) of the game restricted to S1 x S2 such that
    unsampled row `row` earns >= u1 against phi2 (or unsampled col `col` earns >= u2 against phi1)?"""
    S1 = sorted(S1); S2 = sorted(S2); k1, k2 = len(S1), len(S2)
    As = A[np.ix_(S1, S2)]; Bs = B[np.ix_(S1, S2)]
    M = 2 * max(np.abs(A).max(), np.abs(B).max()) + 1
    # variables: phi1(k1) phi2(k2) u1 u2 b1(k1) b2(k2)
    N = 2 * k1 + 2 * k2 + 2
    i_p1 = 0; i_p2 = k1; i_u1 = k1 + k2; i_u2 = i_u1 + 1; i_b1 = i_u2 + 1; i_b2 = i_b1 + k1
    rows, lo, hi = [], [], []
    def add(coef, l, h):
        r = np.zeros(N)
        for j, a in coef: r[j] += a
        rows.append(r); lo.append(l); hi.append(h)
    add([(i_p1 + s, 1) for s in range(k1)], 1, 1)
    add([(i_p2 + s, 1) for s in range(k2)], 1, 1)
    for s in range(k1):  # u1 - As[s] phi2 in [0, M b]
        add([(i_u1, 1)] + [(i_p2 + t, -As[s, t]) for t in range(k2)], 0, np.inf)
        add([(i_u1, 1)] + [(i_p2 + t, -As[s, t]) for t in range(k2)] + [(i_b1 + s, -M)], -np.inf, 0)
        add([(i_p1 + s, 1), (i_b1 + s, 1)], -np.inf, 1)
    for t in range(k2):
        add([(i_u2, 1)] + [(i_p1 + s, -Bs[s, t]) for s in range(k1)], 0, np.inf)
        add([(i_u2, 1)] + [(i_p1 + s, -Bs[s, t]) for s in range(k1)] + [(i_b2 + t, -M)], -np.inf, 0)
        add([(i_p2 + t, 1), (i_b2 + t, 1)], -np.inf, 1)
    if row is not None:
        add([(i_p2 + t, A[row, S2[t]]) for t in range(k2)] + [(i_u1, -1)], -1e-7, np.inf)
    if col is not None:
        add([(i_p1 + s, B[S1[s], col]) for s in range(k1)] + [(i_u2, -1)], -1e-7, np.inf)
    integ = np.zeros(N); integ[i_b1:] = 1
    lb = np.zeros(N); ub = np.ones(N); lb[[i_u1, i_u2]] = -np.inf; ub[[i_u1, i_u2]] = np.inf
    res = milp(np.zeros(N), constraints=LinearConstraint(np.array(rows), lo, hi),
               integrality=integ, bounds=Bounds(lb, ub))
    return res.status == 0


def esgm(A, B, S1, S2, order='fig1', cand='literal', maxit=200):
    m, n = A.shape; S1 = set(S1); S2 = set(S2)
    for it in range(1, maxit + 1):
        a1 = {i for i in range(m) if i not in S1 and exists_eq_with(A, B, S1, S2, row=i)}
        a2 = {j for j in range(n) if j not in S2 and exists_eq_with(A, B, S1, S2, col=j)}
        if order == 'concurrent' or not (a1 or a2):
            for i in range(m):
                for j in range(n):
                    if cand == 'literal' and (i in S1 or j in S2):
                        continue
                    if cand == 'relaxed' and (i in S1 and j in S2):
                        continue
                    if all(A[i, j] >= A[s, j] for s in S1) and all(B[i, j] >= B[i, s] for s in S2):
                        if i not in S1: a1.add(i)
                        if j not in S2: a2.add(j)
        if not (a1 or a2):
            return S1, S2, it
        S1 |= a1; S2 |= a2
    raise RuntimeError


def x_lb(v, w, W, X):
    vals = [v @ x for x in X]
    return int(np.argmax(vals))
