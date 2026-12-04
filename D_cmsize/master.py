"""Master problem: all equilibria of a sampled game, with standard tools only (SciPy, Gurobi).

1. Two players: iterated elimination of strategies that are strictly dominated by a mixed strategy
   (one LP per strategy).  This does not change the set of equilibria.
2. MIP-Nash (Sandholm, Gilpin, Conitzer 2005) on the remaining game, with b_s = 0 exactly for the
   strategies played with probability at least EPS, so that b encodes the support.  After each
   solution the cut excludes exactly the support just found (not the supersets of it), so one
   equilibrium is returned for every support of an equilibrium (with all probabilities >= EPS).

Welfare mode (welfare=True, used by methods.corrected_wm): MIP-Nash is solved once with the objective
max sum_p pi^p and without the lower bound phi >= EPS (1 - b).  Its feasible set is then exactly the set
of equilibria of the sampled game: s unplayed (phi_s = 0) allows b_s = 0 or 1, and s played forces
b_s = 0 and hence zero regret.  For every feasible point pi^p >= payoff of each sampled strategy, with
equality for played strategies, so pi^p is the payoff of player p and sum_p pi^p is the welfare.
Step 1 does not change the set of equilibria, so it is kept."""
from __future__ import annotations

import numpy as np
import gurobipy as gp
from gurobipy import GRB
from scipy.optimize import linprog

from ipgsolve._shared import polymatrix_payoffs
from ipgsolve.oracle import env

EPS = 1e-6


def _dominated(M, rows, cols, i):
    """Is row i strictly dominated (against columns `cols`) by a mixture of the other rows?"""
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
    """Iterated elimination of strictly dominated strategies (by mixtures) in the bimatrix game (A, B)."""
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


def mipnash(a, P, tl, max_eq=100_000, welfare=False):
    """One equilibrium for every support of an equilibrium of the polymatrix game with own terms a[p] and blocks P[p][k]
    (P[p][k][s,t] = payoff to p playing s against t).  Returns (list of probability vectors, complete).
    welfare=True: one equilibrium of maximal total payoff (see the module docstring); complete = proven optimal."""
    n = len(a)
    sizes = [len(a[p]) for p in range(n)]
    m = gp.Model(env=env())
    m.Params.Threads = 1; m.Params.FeasibilityTol = 1e-9; m.Params.IntFeasTol = 1e-9
    phi = [m.addMVar(sizes[p], lb=0.0, ub=1.0) for p in range(n)]
    b = [m.addMVar(sizes[p], vtype=GRB.BINARY) for p in range(n)]
    pi = m.addMVar(n, lb=-GRB.INFINITY)
    for p in range(n):
        u = a[p] + sum(P[p][k] @ phi[k] for k in range(n) if k != p)
        e = m.addMVar(sizes[p], lb=0.0)
        m.addConstr(phi[p].sum() == 1); m.addConstr(e == pi[p] - u); m.addConstr(phi[p] <= 1 - b[p])
        if not welfare:
            m.addConstr(phi[p] >= EPS * (1 - b[p]))                              # b_s = 0  =>  s is played
        for s in range(sizes[p]):
            m.addGenConstrIndicator(b[p][s].item(), False, e[s].item() <= 0.0)   # played => zero regret
    if welfare:
        m.Params.MIPGap = 1e-9; m.Params.MIPGapAbs = 1e-9
        m.setObjective(pi.sum(), GRB.MAXIMIZE)
        m.Params.TimeLimit = max(0.0, tl())
        m.optimize()
        if m.SolCount == 0:
            return [], False                                  # time limit (the sampled game has an equilibrium)
        pr = [np.maximum(phi[p].X, 0) for p in range(n)]
        pr = [w * (w > 1e-9) for w in pr]
        return [[w / w.sum() for w in pr]], m.Status == GRB.OPTIMAL
    out = []
    while len(out) < max_eq:
        m.Params.TimeLimit = max(0.0, tl())
        m.optimize()
        if m.Status == GRB.TIME_LIMIT:
            return out, False
        if m.SolCount == 0:
            break
        pr = [np.maximum(phi[p].X, 0) for p in range(n)]
        pr = [w * (w > 1e-9) for w in pr]
        out.append([w / w.sum() for w in pr])
        bv = [np.round(b[p].X) for p in range(n)]
        m.addConstr(gp.quicksum(b[p][s].item() if bv[p][s] < 0.5 else 1 - b[p][s].item()
                                for p in range(n) for s in range(sizes[p])) >= 1)
    return out, True


def solve_master(game, S, tl, welfare=False):
    """Equilibria of the game restricted to S, as probability vectors over S[p].  (eqs, complete).
    welfare=True: a single equilibrium of the restricted game with maximal total payoff."""
    a, P = polymatrix_payoffs(game, S)
    n = game.n
    if n == 2:
        A = a[0][:, None] + P[0][1]
        B = (a[1][:, None] + P[1][0]).T
        R, C = iesds(A, B)
        keep = [R, C]
    else:
        keep = [list(range(len(S[p]))) for p in range(n)]
    a2 = [a[p][keep[p]] for p in range(n)]
    P2 = [[P[p][k][np.ix_(keep[p], keep[k])] if k != p else None for k in range(n)] for p in range(n)]
    eqs, ok = mipnash(a2, P2, tl, welfare=welfare)
    out = []
    for e in eqs:
        full = []
        for p in range(n):
            w = np.zeros(len(S[p])); w[keep[p]] = e[p]; full.append(w)
        out.append(full)
    return out, ok
