"""Shared pieces for two-player finite games: Gurobi environment, sample, master problem, corrected eSGM loop.

The master problem (iterated elimination of strictly dominated strategies, then MIP-Nash with one
equilibrium per support) is the one of D_cmsize/master.py in the esgm-correction repository, restricted
to bimatrix games.

A game object G must provide
    G.key(s)                      hashable key of a pure strategy (same strategy space for both players
                                  is not assumed; keys are kept per player)
    G.payoff_matrices(S0, S1)     (A, B): A[i, j], B[i, j] payoffs of players 0 and 1 for (S0[i], S1[j])
    G.initial_sample(p, rng)      list of pure strategies of player p to start from
    G.pricer(p)                   object with add_sample(s) and solve(keys, tl) -> (strategy or None, complete)
"""
from __future__ import annotations

import os
import tempfile
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from scipy.optimize import linprog

EPS = 1e-6          # minimum probability of a played strategy in MIP-Nash
TOL = 1e-7          # pricing: infeasible if the optimal gap is below -TOL

_ENV = None


def env():
    global _ENV
    if _ENV is None:
        _ENV = gp.Env(empty=True)
        _ENV.setParam("OutputFlag", 0)
        _ENV.start()
    return _ENV


def new_model():
    m = gp.Model(env=env())
    m.Params.Threads = 1
    # memory: move the branch-and-bound tree to disk (temp folder, not the synced code folder) beyond 0.5 GB,
    # and stop with an error instead of exhausting the machine if ESGM_MEMLIMIT_GB is set (run_revision.py)
    m.Params.NodefileStart = 0.5
    m.Params.NodefileDir = tempfile.gettempdir()
    if os.environ.get("ESGM_MEMLIMIT_GB"):
        m.Params.MemLimit = float(os.environ["ESGM_MEMLIMIT_GB"])
    m.Params.MIPGap = 1e-9
    m.Params.MIPGapAbs = 1e-9
    m.Params.IntFeasTol = 1e-9
    m.Params.FeasibilityTol = 1e-9
    return m


def pricing_outcome(m, t):
    """Solve a pricing model (maximize the gap variable t) only as far as needed: stop as soon as a solution with
    t >= 0 is found (PR^p(S) feasible) or the bound drops below -TOL (infeasible).
    Returns 'feasible', 'infeasible' or 'unknown' (time limit)."""
    m.Params.BestObjStop = 0.0
    m.Params.BestBdStop = -TOL
    m.optimize()
    if m.Status == GRB.INFEASIBLE:
        return "infeasible"                               # every strategy is sampled
    if m.SolCount > 0 and t.X >= -TOL:
        return "feasible"
    if m.Status in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT) and m.ObjBound < -TOL:
        return "infeasible"
    if m.Status == GRB.OPTIMAL:
        return "infeasible"                               # optimal value < -TOL
    return "unknown"


def nogood(m, x, s):
    """x != s for binary vectors (x an MVar, s a 0/1 array)."""
    s = np.asarray(s)
    m.addConstr(gp.quicksum(1 - x[j] for j in np.where(s > 0.5)[0])
                + gp.quicksum(x[j] for j in np.where(s < 0.5)[0]) >= 1)


class Sample:
    def __init__(self, game):
        self.game = game
        self.S = [[], []]
        self.keys = [set(), set()]

    def add(self, p, s):
        k = self.game.key(s)
        if k in self.keys[p]:
            return False
        self.keys[p].add(k)
        self.S[p].append(np.asarray(s))
        return True


# ---------------------------------------------------------------- master problem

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
    return res.status == 0 and -res.fun > TOL


def iesds(A, B):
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


def mipnash_bimatrix(A, B, tl, max_eq=100_000):
    """One equilibrium for every support of an equilibrium (probabilities >= EPS). (list of (x, y), complete)."""
    m = new_model()
    nA, nB = A.shape
    phi = [m.addMVar(nA, lb=0.0, ub=1.0), m.addMVar(nB, lb=0.0, ub=1.0)]
    b = [m.addMVar(nA, vtype=GRB.BINARY), m.addMVar(nB, vtype=GRB.BINARY)]
    pi = m.addMVar(2, lb=-GRB.INFINITY)
    U = [A @ phi[1], B.T @ phi[0]]
    for p in range(2):
        e = m.addMVar(len(b[p].tolist()), lb=0.0)
        m.addConstr(phi[p].sum() == 1)
        m.addConstr(e == pi[p] - U[p])
        m.addConstr(phi[p] <= 1 - b[p])
        m.addConstr(phi[p] >= EPS * (1 - b[p]))
        for s in range(len(b[p].tolist())):
            m.addGenConstrIndicator(b[p][s].item(), False, e[s].item() <= 0.0)
    out = []
    while len(out) < max_eq:
        m.Params.TimeLimit = max(0.0, tl())
        m.optimize()
        if m.Status == GRB.TIME_LIMIT:
            return out, False
        if m.SolCount == 0:
            break
        pr = [np.maximum(phi[p].X, 0) for p in range(2)]
        pr = [w * (w > 1e-9) for w in pr]
        out.append(tuple(w / w.sum() for w in pr))
        bv = [np.round(b[p].X) for p in range(2)]
        m.addConstr(gp.quicksum(b[p][s].item() if bv[p][s] < 0.5 else 1 - b[p][s].item()
                                for p in range(2) for s in range(len(bv[p]))) >= 1)
    return out, True


def all_equilibria(A, B, tl=lambda: 1e9):
    """All equilibria (one per support) of the bimatrix game (A, B), as full-length probability vectors."""
    R, C = iesds(A, B)
    eqs, ok = mipnash_bimatrix(A[np.ix_(R, C)], B[np.ix_(R, C)], tl)
    out = []
    for x, y in eqs:
        fx = np.zeros(A.shape[0]); fx[R] = x
        fy = np.zeros(A.shape[1]); fy[C] = y
        out.append((fx, fy))
    return out, ok


# ---------------------------------------------------------------- corrected eSGM (pricing only, Remark 2)

def corrected_esgm(game, time_limit=600.0, seed=0, log=False):
    """Pricing loop until PR^p(S) is certified infeasible for both players, then the master problem once.
    Returns a dict with status, final sample, equilibria (as supports over the sample) and statistics."""
    t0 = time.perf_counter()
    tl = lambda: time_limit - (time.perf_counter() - t0)
    rng = np.random.default_rng(seed)
    smp = Sample(game)
    for p in range(2):
        for s in game.initial_sample(p, rng):
            smp.add(p, s)
    n_init = [len(smp.S[p]) for p in range(2)]
    calls, certified, t_pricing = [0, 0], 0, 0.0
    for p in range(2):                                   # PR^p(S) depends on S^p only
        pr = game.pricer(p)
        for s in smp.S[p]:
            pr.add_sample(s)
        while tl() > 0:
            x, complete = pr.solve(smp.keys[p], tl)
            calls[p] += 1
            if not complete:
                break
            if x is None:
                certified += 1
                break
            if smp.add(p, x):
                pr.add_sample(x)
            else:                                        # cannot happen with the no-good cuts; guard
                raise RuntimeError("pricing returned a sampled strategy")
            if log and calls[p] % 50 == 0:
                print(f"  player {p}: {calls[p]} pricing calls, |S^p| = {len(smp.S[p])}, {time.perf_counter() - t0:.1f}s")
    t_pricing = time.perf_counter() - t0
    status, eqs = "time_limit", []
    if certified == 2:                                   # Theorem 1: Phi_S = Phi
        A, B = game.payoff_matrices(smp.S[0], smp.S[1])
        eqs, ok = all_equilibria(A, B, tl)
        status = "done" if ok else "time_limit"
    return dict(status=status, S=smp.S, eqs=eqs, n_init=n_init, calls=calls,
                t_pricing=t_pricing, time=time.perf_counter() - t0)


# ---------------------------------------------------------------- brute force (small games)

def undominated(A):
    """Indices of rows of A not strictly dominated by a mixture of rows (U^p of the note), by one LP per row:
    row i is in U iff some belief mu over columns makes row i a best response."""
    nR, nC = A.shape
    out = []
    for i in range(nR):
        # find mu >= 0, sum mu = 1, (A[s] - A[i]) mu <= 0 for all s
        res = linprog(np.zeros(nC), A_ub=A - A[i], b_ub=np.full(nR, 1e-9),
                      A_eq=np.ones((1, nC)), b_eq=[1.0], bounds=[(0, None)] * nC, method="highs")
        if res.status == 0:
            out.append(i)
    return out


def supports(eqs, S0, S1, game, tol=1e-9):
    """Set of supports, each as (frozenset of keys of player 0, frozenset of keys of player 1)."""
    out = set()
    for x, y in eqs:
        out.add((frozenset(game.key(S0[i]) for i in np.where(x > tol)[0]),
                 frozenset(game.key(S1[j]) for j in np.where(y > tol)[0])))
    return out
