"""The eSGM of Croenert and Minner (2024) and the corrected eSGM of the note.

eSGM: master problem (master.solve_master), subproblem I (a maximiser of CM (18) subject to (19)) and
subproblem II (CM (23) with the cuts (24)-(25)), both from ipgsolve.esgm (D_cmsize/ipgsolve/).
Readings of CM (22): 'all_new' (literal) or 'profile_new' (relaxed).  Order of Figure 1: subproblem II
only when subproblem I adds nothing.

Corrected eSGM (Theorem 1 of the note, pricing only as allowed by Remark 2): each player is
priced until PR^p(S) is infeasible; the master problem is solved once, on the final sample.  Pricing
uses the mixed-integer relaxation of Corollary 1 (P^k = LP relaxation of X^k, McCormick products).
Implementation details that do not affect the certificate: the pricing model is kept and extended
between calls; when the pricing problem is feasible at a belief ybar, a best response to ybar is added
(or the priced strategy itself, if that best response is already sampled); the sample is first filled
with best responses to random beliefs.

Corrected eSGM-WM (corrected_wm, Remark 2 and Section 6 of the note): the same sample initialization and
pricing loop (_certified_sample); once PR^p(S) is infeasible for every p, the master problem is solved once
with the welfare objective CM (47) (master.solve_master(..., welfare=True)) and returns one welfare-maximizing
equilibrium of the full game.  The candidate conditions CM (46) are not used."""
from __future__ import annotations

import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from ipgsolve.esgm import _best_unsampled, _candidates, _nogood, TOL
from ipgsolve.oracle import env, BestResponseOracle
from master import solve_master


class _Sample:
    def __init__(self, n):
        self.S = [[] for _ in range(n)]
        self.keys = [set() for _ in range(n)]

    def add(self, p, s):
        k = tuple(np.round(s).astype(int))
        if k in self.keys[p]:
            return False
        self.keys[p].add(k); self.S[p].append(np.round(np.asarray(s, float)))
        return True


def _x_lb(game, smp, tl):
    zero = [np.zeros(game.dim(k)) for k in range(game.n)]
    for p in range(game.n):
        smp.add(p, _best_unsampled(game, p, [], game.gradient(p, zero), -np.inf, tl))


def esgm(game, reading="profile_new", time_limit=600.0):
    t0 = time.perf_counter(); tl = lambda: time_limit - (time.perf_counter() - t0)
    n = game.n
    smp = _Sample(n); _x_lb(game, smp, tl)
    status, eqs, rounds = "time_limit", [], 0
    while tl() > 0:
        rounds += 1
        eqs, ok = solve_master(game, smp.S, tl)
        if not ok:
            break
        grew = False
        for pr in eqs:                                              # subproblem I
            xs = [sum(w * s for w, s in zip(pr[k], smp.S[k])) for k in range(n)]
            for p in range(n):
                g = game.gradient(p, xs)
                s = _best_unsampled(game, p, smp.S[p], g, float(g @ xs[p]), tl)
                if s is not None and smp.add(p, s):
                    grew = True
        if tl() <= 0:
            break
        if grew:
            continue
        cands, complete = _candidates(game, smp.S, None, tl, reading)   # subproblem II
        if not complete:
            break
        for xc in cands:
            for p in range(n):
                grew |= smp.add(p, xc[p])
        if not grew:
            status = "done"; break
    return dict(status=status, S=smp.S, eqs=eqs if status == "done" else [], rounds=rounds,
                time=time.perf_counter() - t0)


class Pricer:
    """Persistent mixed-integer pricing model PR^p(S) of Corollary 1 (LP relaxation of X^k)."""

    def __init__(self, game, p):
        self.game, self.p = game, p
        m = gp.Model(env=env())
        m.Params.Threads = 1; m.Params.MIPGap = 1e-9; m.Params.IntFeasTol = 1e-9; m.Params.FeasibilityTol = 1e-9
        d = game.dim(p)
        self.x = m.addMVar(d, vtype=GRB.BINARY)
        if game.A[p].size:
            m.addConstr(game.A[p] @ self.x <= game.b[p])
        self.y, bil = {}, []
        for k in range(game.n):
            if k == p:
                continue
            yk = m.addMVar(game.dim(k), lb=0.0, ub=1.0)
            if game.A[k].size:
                m.addConstr(game.A[k] @ yk <= game.b[k])
            self.y[k] = yk
            Qk = game.Q[p][k]                                   # ybar_k^T Qk x = sum_ij Qk[i,j] y_i x_j
            for i, j in zip(*np.nonzero(Qk)):
                w = m.addVar(lb=0.0, ub=1.0)                    # w = y_i x_j (McCormick, exact as x_j is binary)
                m.addConstr(w <= self.x[j].item()); m.addConstr(w <= yk[i].item())
                m.addConstr(w >= yk[i].item() - (1 - self.x[j].item()))
                bil.append((Qk[i, j], w))
        self.t = m.addVar(lb=-GRB.INFINITY, ub=1e6)
        self.val_x = game.c[p] @ self.x + gp.quicksum(q * w for q, w in bil)
        m.setObjective(self.t, GRB.MAXIMIZE)
        self.m = m
        self.oracle = BestResponseOracle(game, p)

    def add_sample(self, s):
        s = np.asarray(s, float)
        _nogood(self.m, self.x, s)                              # x not in S^p
        val_s = float(self.game.c[self.p] @ s) + gp.quicksum((self.game.Q[self.p][k] @ s) @ self.y[k] for k in self.y)
        self.m.addConstr(self.val_x - val_s >= self.t)          # x at least as good as s against ybar

    def solve(self, keys, tl):
        """Strategy to add, or None if PR^p(S) is infeasible; second value False on time limit."""
        self.m.Params.TimeLimit = max(0.0, tl())
        self.m.optimize()
        if self.m.Status == GRB.TIME_LIMIT:                    # no proof either way
            if self.m.SolCount == 0 or self.t.X < -TOL:
                return None, False
        if self.m.SolCount == 0 or self.t.X < -TOL:
            return None, True
        ybar = {k: np.clip(self.y[k].X, 0, 1) for k in self.y}
        g = np.array(self.game.c[self.p], float) + sum(self.game.Q[self.p][k].T @ ybar[k] for k in ybar)
        b = np.round(self.oracle.solve(g)[0])
        if tuple(b.astype(int)) not in keys:
            return b, True
        return np.round(self.x.X), True


def _certified_sample(game, tl, n_warm, seed):
    """Sample initialization and pricing loop shared by `corrected` and `corrected_wm`.
    Returns (sample, number of pricing calls, number of players whose PR^p(S) was proven infeasible)."""
    n = game.n
    smp = _Sample(n); _x_lb(game, smp, tl)
    rng = np.random.default_rng(seed)
    orc = [BestResponseOracle(game, k) for k in range(n)]
    V = {k: [np.round(orc[k].solve(rng.normal(size=game.dim(k)))[0]) for _ in range(max(20, 2 * game.dim(k)))]
         for k in range(n)}
    for _ in range(n_warm):                                     # best responses to random beliefs
        means = []
        for k in range(n):
            idx = rng.choice(len(V[k]), size=min(len(V[k]), int(rng.integers(1, 4))), replace=False)
            lam = rng.dirichlet(np.ones(len(idx)))
            means.append(sum(l * V[k][i] for l, i in zip(lam, idx)))
        for p in range(n):
            smp.add(p, np.round(orc[p].solve(game.gradient(p, means))[0]))
    calls, certified = 0, 0
    for p in range(n):                                          # PR^p(S) depends on S^p only
        pr = Pricer(game, p)
        for s in smp.S[p]:
            pr.add_sample(s)
        while tl() > 0:
            x, complete = pr.solve(smp.keys[p], tl); calls += 1
            if not complete:
                break
            if x is None:
                certified += 1; break
            if smp.add(p, x):
                pr.add_sample(x)
    return smp, calls, certified


def _corrected(game, time_limit, n_warm, seed, welfare):
    t0 = time.perf_counter(); tl = lambda: time_limit - (time.perf_counter() - t0)
    smp, calls, certified = _certified_sample(game, tl, n_warm, seed)
    status, eqs = "time_limit", []
    if certified == game.n:                                     # Theorem 1: Phi_S = Phi
        eqs, ok = solve_master(game, smp.S, tl, welfare=welfare)
        status = "done" if ok else "time_limit"
    return dict(status=status, S=smp.S, eqs=eqs if status == "done" else [], rounds=calls,
                time=time.perf_counter() - t0)


def corrected(game, time_limit=600.0, n_warm=2000, seed=0):
    """Corrected eSGM: all equilibria of the game (one for each support)."""
    return _corrected(game, time_limit, n_warm, seed, welfare=False)


def corrected_wm(game, time_limit=600.0, n_warm=2000, seed=0):
    """Corrected eSGM-WM: one welfare-maximizing equilibrium of the game.  Same pricing certificate as `corrected`;
    once PR^p(S) is infeasible for every p, Phi_S = Phi (Theorem 1), so one welfare-maximizing equilibrium of the
    sampled game (master problem with objective CM (47), solved once) is one of the full game.  CM (46) is not used."""
    return _corrected(game, time_limit, n_warm, seed, welfare=True)
