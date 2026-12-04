"""All extreme Nash equilibria of a bimatrix game with integer payoffs, in exact rational arithmetic,
with standard tools only (NumPy, SciPy, fractions).  Replaces lrsnash (Avis et al. 2010) in this code.

Method (von Stengel 2002, Avis et al. 2010):
1. Iterated elimination of pure strategies that are strictly dominated by a mixed strategy (one LP per
   strategy, SciPy/HiGHS).  A strategy is removed only if the dominance margin exceeds 1e-7, so every
   removed strategy is strictly dominated; this does not change the set of equilibria, and every extreme
   equilibrium of the game is an extreme equilibrium of the reduced game padded with zeros.
2. Vertex enumeration of the best-response polytopes of the reduced game, after shifting payoffs to be
   positive:  P = {x >= 0 : B'^T x <= 1},  Q = {y >= 0 : A' y <= 1}.  Every choice of m (resp. n) tight
   constraints is solved in floating point (batched); candidate vertices are then recomputed and checked
   exactly with fractions.  The constraint matrices are integer, so a nonsingular choice has |det| >= 1.
3. The extreme equilibria are the completely labeled vertex pairs (x, y) != (0, 0), normalized.
The output has the same form as the lrsnash wrapper it replaces: a list of (x, y), numpy object arrays of
Fractions over the full strategy sets, in a canonical (sorted) order."""
from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

MAX_BASES = 3_000_000          # guard against vertex enumeration on large reduced games


def _dominated(M, rows, cols, i):
    others = [r for r in rows if r != i]
    if not others:
        return False
    k = len(others)
    A_ub = np.hstack([-M[np.ix_(others, cols)].T, np.ones((len(cols), 1))])
    res = linprog(np.r_[np.zeros(k), -1.0], A_ub=A_ub, b_ub=-M[i, cols],
                  A_eq=np.r_[np.ones(k), 0.0][None], b_eq=[1.0],
                  bounds=[(0, None)] * k + [(None, 1.0)], method="highs")
    return res.status == 0 and -res.fun > 1e-7


def iesds(A, B):
    """Rows and columns that survive iterated elimination of strictly dominated strategies (by mixtures)."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    R, C = list(range(A.shape[0])), list(range(A.shape[1]))
    changed = True
    while changed:
        changed = False
        for i in list(R):
            if len(R) > 1 and _dominated(A, R, C, i):
                R.remove(i); changed = True
        for j in list(C):
            if len(C) > 1 and _dominated(B.T, C, R, j):
                C.remove(j); changed = True
    return R, C


def _solve_exact(M, b):
    """Exact solution of the square system M z = b (lists of Fractions); None if singular."""
    k = len(M)
    T = [list(M[r]) + [b[r]] for r in range(k)]
    for col in range(k):
        piv = next((r for r in range(col, k) if T[r][col] != 0), None)
        if piv is None:
            return None
        T[col], T[piv] = T[piv], T[col]
        p = T[col][col]
        T[col] = [a / p for a in T[col]]
        for r in range(k):
            if r != col and T[r][col] != 0:
                f = T[r][col]
                T[r] = [a - f * c for a, c in zip(T[r], T[col])]
    return [T[r][k] for r in range(k)]


def _vertices(G):
    """Vertices of {z in R^d : z >= 0, G z <= 1} (G integer, positive) with their sets of tight constraints.
    Constraint t < d is z_t >= 0; constraint d + r is (G z)_r <= 1."""
    G = np.asarray(G)
    r_, d = G.shape
    rows = np.vstack([np.eye(d), G.astype(float)])            # all constraints as rows, rhs 0 then 1
    rhs = np.r_[np.zeros(d), np.ones(r_)]
    nb = 0
    cand = {}
    subsets = itertools.combinations(range(d + r_), d)
    while True:
        chunk = list(itertools.islice(subsets, 50_000))
        if not chunk:
            break
        nb += len(chunk)
        if nb > MAX_BASES:
            raise RuntimeError("reduced game too large for exact vertex enumeration")
        idx = np.array(chunk)
        Ms = rows[idx]; bs = rhs[idx]
        det = np.linalg.det(Ms)
        ok = np.abs(det) > 0.5
        if not ok.any():
            continue
        z = np.linalg.solve(Ms[ok], bs[ok][..., None])[..., 0]
        feas = (z >= -1e-7).all(axis=1) & ((z @ G.T.astype(float)) <= 1 + 1e-7).all(axis=1)
        for zz, sub in zip(z[feas], idx[ok][feas]):
            key = tuple(np.round(zz, 7))
            if key not in cand:
                cand[key] = tuple(sub)
    Gf = [[Fraction(int(g)) for g in row] for row in G]
    out = {}
    for sub in cand.values():
        M = []; b = []
        for t in sub:
            if t < d:
                e = [Fraction(0)] * d; e[t] = Fraction(1); M.append(e); b.append(Fraction(0))
            else:
                M.append(Gf[t - d]); b.append(Fraction(1))
        z = _solve_exact(M, b)
        if z is None or any(a < 0 for a in z):
            continue
        Gz = [sum(g * a for g, a in zip(row, z)) for row in Gf]
        if any(v > 1 for v in Gz):
            continue
        tight = frozenset([t for t in range(d) if z[t] == 0] + [d + r for r in range(r_) if Gz[r] == 1])
        out[tuple(z)] = tight
    return out


def extreme_equilibria(A, B):
    """All extreme Nash equilibria of the bimatrix game (A, B) (integer payoffs, A[i, j] to player 1 when
    row i meets column j).  Returns a sorted list of (x, y) numpy object arrays of Fractions."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    if not (np.allclose(A, np.round(A)) and np.allclose(B, np.round(B))):
        raise ValueError("integer payoffs expected")
    m0, n0 = A.shape
    R, C = iesds(A, B)
    Ar = np.round(A[np.ix_(R, C)]).astype(np.int64); Br = np.round(B[np.ix_(R, C)]).astype(np.int64)
    m, n = Ar.shape
    Ap = Ar - Ar.min() + 1; Bp = Br - Br.min() + 1
    # P: x in R^m, x >= 0 (labels 0..m-1), B'^T x <= 1 (labels m..m+n-1)
    VP = _vertices(Bp.T)
    # Q: y in R^n, y >= 0 (labels m..m+n-1), A' y <= 1 (labels 0..m-1)
    VQ = {}
    for y, t in _vertices(Ap).items():
        VQ[y] = frozenset((m + s) if s < n else (s - n) for s in t)
    full = frozenset(range(m + n))
    eqs = []
    for x, lx in VP.items():
        if all(a == 0 for a in x):
            continue
        for y, ly in VQ.items():
            if all(a == 0 for a in y):
                continue
            if lx | ly == full:
                sx = sum(x); sy = sum(y)
                xf = np.array([Fraction(0)] * m0, dtype=object); yf = np.array([Fraction(0)] * n0, dtype=object)
                for k, i in enumerate(R):
                    xf[i] = x[k] / sx
                for k, j in enumerate(C):
                    yf[j] = y[k] / sy
                eqs.append((xf, yf))
    eqs.sort(key=lambda e: (tuple(e[0]), tuple(e[1])))
    return eqs


lrs_eq = extreme_equilibria          # drop-in name used by the original scripts
