"""Unified implementation of the eSGM of Croenert & Minner (2024) for bimatrix games, with explicit
interpretive options, and of the corrected eSGM (belief-based pricing).

Options for the original eSGM
  order : 'fig1'       subproblem II is solved only if subproblem I returns nothing (CM Figure 1)
          'concurrent' both subproblems are solved in every iteration
  cand  : 'literal'    candidates satisfy CM (22) as written: for n=2 both components unsampled
          'relaxed'    candidates are profiles in X minus S (at least one component unsampled; CM Figure 1 box)
  Subproblem I adds every x^p in X^p minus S^p with Pi^p(x^p, w^{-p}) >= Pi^p(w) for some w in Phi_S
  (all solutions of (18)-(19)); subproblem II adds the components of every profile satisfying (21) for all
  players and the chosen version of (22). Using all solutions and all candidates is the most permissive
  reading: CM's cuts (24)-(25) and reduction step only remove candidates.
Corrected eSGM: subproblem I as above; if it adds nothing, for each player add one x in X^p minus S^p for
which the pricing LP is feasible; stop when nothing is added.
"""
import itertools
import numpy as np
from scipy.optimize import linprog

TOL = 1e-9


def all_ne(A, B, rows=None, cols=None):
    """All Nash equilibria of (A,B) restricted to rows x cols, by equal-size support enumeration
    (complete for nondegenerate games). Returns list of (x, y) full-length vectors."""
    m, n = A.shape
    rows = list(range(m)) if rows is None else sorted(rows)
    cols = list(range(n)) if cols is None else sorted(cols)
    out = []
    for k in range(1, min(len(rows), len(cols)) + 1):
        for I in itertools.combinations(rows, k):
            for J in itertools.combinations(cols, k):
                M = np.zeros((k + 1, k + 1)); M[:k, :k] = A[np.ix_(I, J)]; M[:k, k] = -1; M[k, :k] = 1
                N = np.zeros((k + 1, k + 1)); N[:k, :k] = B[np.ix_(I, J)].T; N[:k, k] = -1; N[k, :k] = 1
                r = np.zeros(k + 1); r[k] = 1
                try:
                    sy = np.linalg.solve(M, r); sx = np.linalg.solve(N, r)
                except np.linalg.LinAlgError:
                    continue
                if (sy[:k] <= TOL).any() or (sx[:k] <= TOL).any():
                    continue
                y = np.zeros(n); x = np.zeros(m); y[list(J)] = sy[:k]; x[list(I)] = sx[:k]
                u1 = A @ y; u2 = B.T @ x
                if max(u1[rows]) > sy[k] + 1e-7 or max(u2[cols]) > sx[k] + 1e-7:
                    continue
                out.append((x, y))
    return out


def is_ne(A, B, x, y, tol=1e-7):
    return (A @ y).max() <= x @ A @ y + tol and (B.T @ x).max() <= x @ B @ y + tol


def key(e):
    return tuple(np.round(np.r_[e[0], e[1]], 6))


def esgm(A, B, S1, S2, order='fig1', cand='literal', maxit=1000):
    m, n = A.shape; S1 = set(S1); S2 = set(S2)
    for it in range(1, maxit + 1):
        Phi = all_ne(A, B, S1, S2)
        a1, a2 = set(), set()
        for x, y in Phi:
            u1 = A @ y; u2 = B.T @ x; v1 = x @ u1; v2 = u2 @ y
            a1 |= {i for i in range(m) if i not in S1 and u1[i] >= v1 - TOL}
            a2 |= {j for j in range(n) if j not in S2 and u2[j] >= v2 - TOL}
        if order == 'concurrent' or not (a1 or a2):
            for i in range(m):
                for j in range(n):
                    if cand == 'literal' and (i in S1 or j in S2):
                        continue
                    if cand == 'relaxed' and (i in S1 and j in S2):
                        continue
                    if all(A[i, j] >= A[s, j] - TOL for s in S1) and all(B[i, j] >= B[i, s] - TOL for s in S2):
                        if i not in S1: a1.add(i)
                        if j not in S2: a2.add(j)
        if not (a1 or a2):
            return Phi, S1, S2, it
        S1 |= a1; S2 |= a2
    raise RuntimeError('no termination')


def priced(P, S, x, R=None):
    """Feasibility of the pricing LP: exists mu in simplex over columns of P with P[x]mu >= P[s]mu for all s in S
    (and, if R is given, for all s in R, i.e. x a best response over R)."""
    comp = sorted(set(S) | (set(R) if R is not None else set()))
    n = P.shape[1]
    A_ub = np.hstack([P[comp] - P[x], np.ones((len(comp), 1))])
    res = linprog(np.r_[np.zeros(n), -1], A_ub=A_ub, b_ub=np.zeros(len(comp)),
                  A_eq=np.r_[np.ones(n), 0][None], b_eq=[1], bounds=[(0, None)] * n + [(None, None)])
    return res.status == 0 and -res.fun >= -TOL


def corrected(A, B, S1, S2, strong=False, maxit=1000):
    m, n = A.shape; S1 = set(S1); S2 = set(S2)
    for it in range(1, maxit + 1):
        Phi = all_ne(A, B, S1, S2)
        a1, a2 = set(), set()
        for x, y in Phi:
            u1 = A @ y; u2 = B.T @ x; v1 = x @ u1; v2 = u2 @ y
            a1 |= {i for i in range(m) if i not in S1 and u1[i] >= v1 - TOL}
            a2 |= {j for j in range(n) if j not in S2 and u2[j] >= v2 - TOL}
        if not (a1 or a2):
            p1 = [i for i in range(m) if i not in S1 and priced(A, S1, i, range(m) if strong else None)]
            p2 = [j for j in range(n) if j not in S2 and priced(B.T, S2, j, range(n) if strong else None)]
            if p1: a1.add(p1[0])
            if p2: a2.add(p2[0])
        if not (a1 or a2):
            return Phi, S1, S2, it
        S1 |= a1; S2 |= a2
    raise RuntimeError('no termination')
