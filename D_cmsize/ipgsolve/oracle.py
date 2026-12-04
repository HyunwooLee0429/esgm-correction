"""Best-response oracles: persistent MILP models whose objective is updated
in place, so each call is a warm re-solve."""
from __future__ import annotations

import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

_ENV = None


def env():
    global _ENV
    if _ENV is None:
        _ENV = gp.Env(empty=True)
        _ENV.setParam("OutputFlag", 0)
        _ENV.start()
    return _ENV


class BestResponseOracle:
    """max g . x  over X_p = {A x <= b, lb <= x <= ub, x_I integer}."""

    def __init__(self, game, p: int, threads: int = 1):
        self.game, self.p = game, p
        d = game.dim(p)
        m = gp.Model(env=env())
        m.Params.Threads = threads
        m.Params.MIPGap = 0.0
        m.Params.MIPGapAbs = 1e-9
        m.Params.IntFeasTol = 1e-9
        m.Params.FeasibilityTol = 1e-9
        vt = [GRB.INTEGER if game.integer[p][j] else GRB.CONTINUOUS for j in range(d)]
        lb = game.lb[p]
        ub = [u if np.isfinite(u) else GRB.INFINITY for u in game.ub[p]]
        self.x = m.addMVar(d, lb=lb, ub=ub, vtype=vt)
        if game.A[p].size:
            m.addConstr(game.A[p] @ self.x <= game.b[p])
        m.ModelSense = GRB.MAXIMIZE
        self.m = m
        self.calls = 0
        self.time = 0.0

    def solve(self, g, pool: int = 1):
        """Return (x*, value) or a list of up to `pool` best solutions.  value is the full payoff
        g.x - 1/2 x^T Qown x (a MIQP when the game has an own-quadratic term)."""
        t0 = time.perf_counter()
        if self.game.has_own(self.p):
            self.m.setObjective(np.asarray(g, float) @ self.x - 0.5 * self.x @ self.game.Qown[self.p] @ self.x,
                                GRB.MAXIMIZE)
        else:
            self.x.Obj = np.asarray(g, float)
        if pool > 1:
            self.m.Params.PoolSolutions = pool
            self.m.Params.PoolSearchMode = 1
        self.m.optimize()
        st = self.m.Status
        if st == GRB.UNBOUNDED or st == GRB.INF_OR_UNBD:
            raise RuntimeError("unbounded best response")
        if st != GRB.OPTIMAL:
            raise RuntimeError(f"best response status {st}")
        mask = self.game.integer[self.p]
        out = []
        nsol = min(pool, self.m.SolCount) if pool > 1 else 1
        for k in range(nsol):
            if pool > 1:
                self.m.Params.SolutionNumber = k
                xv = np.array(self.x.Xn)
            else:
                xv = np.array(self.x.X)
            xv[mask] = np.round(xv[mask])
            out.append((xv, self.game.pure_value(self.p, g, xv)))
        if pool > 1:
            self.m.Params.PoolSolutions = 1
            self.m.Params.PoolSearchMode = 0
        self.calls += 1
        self.time += time.perf_counter() - t0
        return out if pool > 1 else out[0]


def regrets(game, xs, oracles):
    """Per-player regret (best-response value minus current payoff) of the
    mean profile xs.  Zero regrets for all players <=> Nash equilibrium
    (mixed if xs are means of mixed strategies; Carvalho et al. Thm 1)."""
    if game.Qown is not None:
        raise NotImplementedError("regrets of a mean profile need payoffs linear in the own strategy; "
                                  "use verify.certify on the mixed profile")
    out, brs = [], []
    for p in range(game.n):
        g = game.gradient(p, xs)
        xb, zb = oracles[p].solve(g)
        out.append(zb - float(g @ xs[p]))
        brs.append(xb)
    return np.array(out), brs
