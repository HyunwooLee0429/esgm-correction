"""Competitive uncapacitated lot-sizing game of Croenert and Minner (2024), e-companion EC.5 (after Carvalho et
al. 2018b), two players, with an exact pricing problem.

Game.  Player p chooses setup periods y in {0,1}^T.  The state of p in period t is the last setup period
sigma_t <= t (or None, coded -1, if p has not set up yet).  In period t the payoff of p is
    k^2 / b_t   with  k = max(price_t - c^p_{sigma^p_t}, 0)   if sigma^p_t is defined, and 0 otherwise,
where price_t = (a_t + sum of c^i_{sigma^i_t} over the players i in the market) / (number in market + 1),
CM (EC.7)-(EC.9); the total payoff subtracts f^p per setup.  Who is in the market is read as
    market="active": players with sigma_t defined, i.e. set up at or before t, also when their quantity
                     under (EC.7) is zero ("Setup at or before t" in Table EC.2);        [default]
    market="setup":  players with a setup in t (y_t = 1), the literal sum in (EC.8) ("Setup in period t").
Either way the payoff of p in period t depends on the competitor only through her state in t.

Pricing.  With states as nodes of a layered network (node (t, sigma), arcs "no setup in t+1" (t, sigma) ->
(t+1, sigma) and "setup in t+1" (t, sigma) -> (t+1, t+1)), production plans are exactly the paths, and the
node marginals m_{t,sigma} = Pr_mu(sigma^q_t = sigma) of a belief mu are exactly the node flows of a unit
flow (the flow polytope is integral).  The expected payoff of x against mu is
    sum_t pi_t(sigma^p_t(x), .) . m_t  -  f^p |x|,
so PR^p(S) is the MILP: x binary, own path (node indicators U), competitor flow m, products U * (linear in m)
linearized exactly, no-good cuts for S^p.  No relaxation is involved, so the pricing problem is exact."""
from __future__ import annotations

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from core import new_model, nogood, pricing_outcome, TOL


def states(y):
    """sigma_t for t = 0..T-1 (last setup period <= t, -1 if none)."""
    out, last = np.empty(len(y), int), -1
    for t, v in enumerate(y):
        if v > 0.5:
            last = t
        out[t] = last
    return out


class LotSizingGame:
    def __init__(self, a, b, f, cbar, market="active", decay=0.35):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.T = len(a)
        self.f = np.asarray(f, float)                     # setup cost per player
        T = self.T
        self.c = [cb * (1 - decay * np.arange(T) / T) for cb in cbar]   # c^p_t, CM EC.5.2
        self.market = market
        # Pi[p][t][i, j]: period-t payoff of p when p is in state i-1 and the competitor in state j-1
        self.Pi = [[self._period_table(p, t) for t in range(T)] for p in range(2)]

    @staticmethod
    def random(T, seed, market="active"):
        """Instance generator of CM EC.5.2: a_t ~ U{20,30}, b_t ~ U{3,5}, f = 1, cbar ~ U{29,31}."""
        rng = np.random.default_rng(seed)
        return LotSizingGame(rng.integers(20, 31, T), rng.integers(3, 6, T), [1.0, 1.0],
                             rng.integers(29, 32, 2).astype(float), market)

    def _period_table(self, p, t):
        q = 1 - p
        tab = np.zeros((t + 2, t + 2))
        for i in range(t + 2):
            sp = i - 1
            if sp < 0:
                continue
            for j in range(t + 2):
                sq = j - 1
                if self.market == "active":
                    mk = [(p, sp)] + ([(q, sq)] if sq >= 0 else [])
                else:
                    mk = [(r, s) for r, s in ((p, sp), (q, sq)) if s == t]
                price = (self.a[t] + sum(self.c[r][s] for r, s in mk)) / (len(mk) + 1)
                k = max(price - self.c[p][sp], 0.0)
                tab[i, j] = k * k / self.b[t]
        return tab

    # ---------------------------------------------------------------- game interface
    def key(self, y):
        return tuple(int(v > 0.5) for v in y)

    def payoff(self, p, x, y):
        sx, sy = states(x), states(y)
        return sum(self.Pi[p][t][sx[t] + 1, sy[t] + 1] for t in range(self.T)) - self.f[p] * np.sum(x)

    def payoff_matrices(self, S0, S1):
        st0 = np.array([states(s) for s in S0]) + 1
        st1 = np.array([states(s) for s in S1]) + 1
        A = np.zeros((len(S0), len(S1))); B = np.zeros((len(S0), len(S1)))
        for t in range(self.T):
            A += self.Pi[0][t][st0[:, t][:, None], st1[:, t][None, :]]
            B += self.Pi[1][t][st1[:, t][None, :], st0[:, t][:, None]]
        A -= self.f[0] * np.array([np.sum(s) for s in S0])[:, None]
        B -= self.f[1] * np.array([np.sum(s) for s in S1])[None, :]
        return A, B

    def marginals(self, plans, weights):
        """Node marginals m[t] (length t+2) of a belief that plays plans[k] with probability weights[k]."""
        m = [np.zeros(t + 2) for t in range(self.T)]
        for y, w in zip(plans, weights):
            for t, s in enumerate(states(y)):
                m[t][s + 1] += w
        return m

    def best_response(self, p, m):
        """Best response of p to node marginals m, by dynamic programming over the state network."""
        T, f = self.T, self.f[p]
        E = [self.Pi[p][t] @ m[t] for t in range(T)]     # E[t][i]: expected period payoff in own state i-1
        # V[t][i]: best value of periods t..T-1 given state i-1 at t (period t included)
        V = [None] * T
        choice = [None] * T
        V[T - 1] = E[T - 1].copy()
        for t in range(T - 2, -1, -1):
            V[t] = np.empty(t + 2); choice[t] = np.empty(t + 2, int)
            setup_val = V[t + 1][t + 2] - f              # state t+1 at period t+1 has index t+2
            for i in range(t + 2):
                keep = V[t + 1][i]
                if setup_val > keep + 1e-12:
                    V[t][i] = E[t][i] + setup_val; choice[t][i] = 1
                else:
                    V[t][i] = E[t][i] + keep; choice[t][i] = 0
        # period 0: state -1 (no setup, index 0) or 0 (setup, index 1)
        y = np.zeros(T, int)
        i = 1 if V[0][1] - f > V[0][0] + 1e-12 else 0
        y[0] = i
        for t in range(T - 1):
            if choice[t][i] == 1:
                y[t + 1] = 1; i = t + 2
        return y

    def initial_sample(self, p, rng, n_warm=200):
        """x_LB (best response to a competitor who never sets up) and best responses to random beliefs,
        each a mixture of at most three random plans of the competitor.  All are best responses to beliefs,
        so all lie in U^p."""
        T = self.T
        out = [self.best_response(p, self.marginals([np.zeros(T)], [1.0]))]
        for _ in range(n_warm):
            k = int(rng.integers(1, 4))
            plans = [rng.random(T) < rng.uniform(0.05, 0.6) for _ in range(k)]
            out.append(self.best_response(p, self.marginals(plans, rng.dirichlet(np.ones(k)))))
        return out

    def pricer(self, p):
        return LotSizingPricer(self, p)


class LotSizingPricer:
    """Exact PR^p(S) (see the module docstring)."""

    def __init__(self, game, p):
        self.game, self.p = game, p
        T = game.T
        m = new_model()
        self.x = m.addMVar(T, vtype=GRB.BINARY)
        # own path: node values U[t][i] (forced to 0/1 by the binary x), arcs keep/setup
        U = [m.addMVar(t + 2, lb=0.0, ub=1.0) for t in range(T)]
        M = [m.addMVar(t + 2, lb=0.0, ub=1.0) for t in range(T)]    # competitor node marginals
        for (N, own) in ((U, True), (M, False)):
            m.addConstr(N[0].sum() == 1)
            if own:
                m.addConstr(N[0][1] == self.x[0]); m.addConstr(N[0][0] == 1 - self.x[0])
            for t in range(1, T):
                e = m.addMVar(t + 1, lb=0.0, ub=1.0)                  # setup arcs from (t-1, i)
                m.addConstr(e <= N[t - 1])
                m.addConstr(N[t][: t + 1] == N[t - 1] - e)            # keep arcs
                m.addConstr(N[t][t + 1] == e.sum())
                if own:
                    m.addConstr(N[t][t + 1] == self.x[t])
        self.U, self.M = U, M
        # value of x: sum_t sum_i U[t][i] * (Pi[t][i] . M[t])  -  f |x|
        terms = []
        for t in range(T):
            Pi = game.Pi[p][t]
            for i in range(1, t + 2):                                 # state -1 earns nothing
                ub = float(Pi[i].max())
                if ub <= 0:
                    continue
                Et = Pi[i] @ M[t]
                w = m.addVar(lb=0.0, ub=ub)
                m.addConstr(w <= ub * U[t][i]); m.addConstr(w <= Et)
                m.addConstr(w >= Et - ub * (1 - U[t][i]))
                terms.append(w)
        self.val_x = gp.quicksum(terms) - game.f[p] * self.x.sum()
        self.t = m.addVar(lb=-1e6, ub=1e6)
        m.setObjective(self.t, GRB.MAXIMIZE)
        self.m = m

    def add_sample(self, s):
        nogood(self.m, self.x, s)
        st = states(s) + 1
        val_s = gp.quicksum(self.game.Pi[self.p][t][st[t]] @ self.M[t] for t in range(self.game.T)) \
            - self.game.f[self.p] * float(np.sum(s))
        self.m.addConstr(self.val_x - val_s >= self.t)

    def solve(self, keys, tl):
        m = self.m
        m.Params.TimeLimit = max(0.0, tl())
        out = pricing_outcome(m, self.t)
        if out != "feasible":
            return None, out == "infeasible"
        marg = [np.clip(Mt.X, 0, None) for Mt in self.M]
        b = self.game.best_response(self.p, marg)
        if self.game.key(b) not in keys:
            return b, True
        return np.round(self.x.X).astype(int), True
