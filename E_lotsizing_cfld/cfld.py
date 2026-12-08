"""Competitive facility location and design game of Croenert and Minner (2024), Section 3.2, two players, with a
sound outer relaxation of the pricing problem.

Game.  Locations = customers j in J; player p opens at location i at most one design r (binary x_{ir}), within
budget sum f_{ir} x_{ir} <= B^p (CM (54)-(56)).  Attraction of customer j:
    A^p_j(x) = sum_{i,r} u_{ijr} x_{ir},   u_{ijr} = a_{ir} / (d_ij + 1)^beta  if d_ij <= dmax, else 0   (CM (52)).
Payoff (CM (53)): sum_j w_j A^p_j(x) / (A^p_j(x) + A^q_j(y)), a term being 0 when A^p_j(x) = 0.
Instances are synthetic (the benchmark data of Beresnev (2018) used by CM are not included here); see random().

Pricing.  The payoff is not affine in the competitor's decision, so Corollary 1 of the note does not apply.
With h(b, a) = b / (b + a), increasing in b and decreasing in a, we use a bucketed relaxation:
  * for each customer j, the competitor's attraction a = A^q_j(y) is placed in buckets k = 0 ({0}), 1..K
    ([lo_k, hi_k], geometric); m_{jk} is the belief probability of bucket k;
  * the player's own attraction A^p_j(x) is placed in buckets l = 0 ({0}), 1..K by binaries z_{jl};
  * the expected payoff of x is bounded above by sum_j w_j sum_l z_{jl} sum_k h(hi_l, lo_k) m_{jk},
    that of a sampled s below by sum_j w_j sum_k h(A^p_j(s), hi_k) m_{jk};
  * (m, ybar) satisfy constraints valid for every belief mu with ybar = E_mu[y]: m_j is a distribution,
    sum_k lo_k m_{jk} <= u_j . ybar <= sum_k hi_k m_{jk}, 1 - m_{j0} <= sum of ybar in range of j, and ybar
    lies in the linear programming relaxation of the competitor's strategy set.
Every feasible (x, mu) of PR^p(S) yields a feasible point of the relaxation, so infeasibility of the relaxation
certifies infeasibility of PR^p(S) (sound), but not conversely (conservative).  The products z * (linear in m)
are linearized exactly because z is binary.  When the relaxation is feasible, the priced x is added."""
from __future__ import annotations

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from core import new_model, nogood, pricing_outcome, TOL


def h(b, a):
    b = np.asarray(b, float); a = np.asarray(a, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(b > 0, b / (b + a), 0.0)
    return out


class CFLDGame:
    def __init__(self, coords, w, a, f, budgets, beta=0.5, dmax=20.0):
        self.coords = np.asarray(coords, float)
        self.L = len(coords)
        self.R = a.shape[1]
        self.w = np.asarray(w, float)
        self.a, self.fc = np.asarray(a, float), np.asarray(f, float)      # a[i, r], f[i, r] (shared by players)
        self.B = list(budgets)
        d = np.linalg.norm(self.coords[:, None] - self.coords[None], axis=2)   # d[i, j]
        u = self.a[:, :, None] / (d[:, None, :] + 1.0) ** beta                 # u[i, r, j]
        u[np.broadcast_to(d[:, None, :] > dmax, u.shape)] = 0.0
        self.U = u.reshape(self.L * self.R, self.L).T                          # U[j, i*R + r]
        self.cost = self.fc.reshape(-1)
        self.n = self.L * self.R

    @staticmethod
    def random(L, seed, budgets, beta=0.5, dmax=20.0, side=None):
        """Synthetic instance in the spirit of CM Section 3.2.2: L locations (= customers) uniform on a square
        whose side keeps CM's density of 50 points per 100 x 100 unless given; three designs per location with
        attractiveness and fixed cost increasing in the design; integer demands."""
        rng = np.random.default_rng(seed)
        side = side if side is not None else float(np.sqrt(200.0 * L))
        coords = rng.uniform(0, side, (L, 2)).round()
        a1 = rng.integers(2, 6, L); a2 = a1 + rng.integers(1, 4, L); a3 = a2 + rng.integers(1, 4, L)
        f1 = rng.integers(4, 9, L); f2 = f1 + rng.integers(2, 6, L); f3 = f2 + rng.integers(2, 6, L)
        w = rng.integers(1, 11, L)
        return CFLDGame(coords, w, np.c_[a1, a2, a3], np.c_[f1, f2, f3], budgets, beta, dmax)

    # ---------------------------------------------------------------- game interface
    def key(self, x):
        return tuple(int(v > 0.5) for v in x)

    def attraction(self, X):
        """A[k, j] for strategies X[k]."""
        return np.asarray(X, float) @ self.U.T

    def payoff_matrices(self, S0, S1):
        A0, A1 = self.attraction(S0), self.attraction(S1)                     # (|S0|, J), (|S1|, J)
        P = h(A0[:, None, :], A1[None, :, :]) @ self.w
        Q = h(A1[None, :, :], A0[:, None, :]) @ self.w
        return P, Q

    def payoff(self, p, x, y):
        ax, ay = self.attraction([x])[0], self.attraction([y])[0]
        return float(h(ax, ay) @ self.w)

    def enumerate_strategies(self, p):
        """All feasible strategies of player p (small instances only)."""
        L, R, B = self.L, self.R, self.B[p]
        out = []
        cur = np.zeros(self.n, int)

        def rec(i, left):
            if i == L:
                out.append(cur.copy()); return
            rec(i + 1, left)
            for r in range(R):
                c = self.fc[i, r]
                if c <= left:
                    cur[i * R + r] = 1; rec(i + 1, left - c); cur[i * R + r] = 0
        rec(0, B)
        return out

    def _strategy_constraints(self, m, x, p):
        L, R = self.L, self.R
        m.addConstr(self.cost @ x <= self.B[p])
        for i in range(L):
            m.addConstr(x[i * R:(i + 1) * R].sum() <= 1)

    def best_response(self, p, opp_strats, weights):
        """Exact best response of p to the mixture of competitor strategies opp_strats with given weights (MILP)."""
        m = new_model()
        x = m.addMVar(self.n, vtype=GRB.BINARY)
        self._strategy_constraints(m, x, p)
        Aq = self.attraction(opp_strats)                                       # (K, J)
        obj = []
        for j in range(self.L):
            idx = np.nonzero(self.U[j])[0]
            if len(idx) == 0:
                continue
            Aj = self.U[j, idx] @ x[idx]
            vals = {}
            for k, wt in enumerate(weights):
                key = round(float(Aq[k, j]), 12)
                vals[key] = vals.get(key, 0.0) + wt
            for aval, wt in vals.items():
                rho = m.addVar(lb=0.0, ub=1.0)
                pi = m.addMVar(len(idx), lb=0.0, ub=1.0)                       # pi = rho * x (exact, x binary)
                m.addConstr(pi <= x[idx]); m.addConstr(pi <= rho)
                for t in range(len(idx)):
                    m.addConstr(pi[t] >= rho - (1 - x[idx[t]]))
                m.addConstr(rho * aval + self.U[j, idx] @ pi == Aj)             # rho (A + a) = A
                if aval <= 0:
                    m.addConstr(rho <= x[idx].sum())
                obj.append(self.w[j] * wt * rho)
        m.setObjective(gp.quicksum(obj), GRB.MAXIMIZE)
        m.optimize()
        return np.round(x.X).astype(int)

    def random_strategy(self, p, rng):
        """A random feasible strategy (random order, random designs, until the budget is used)."""
        x = np.zeros(self.n, int); left = self.B[p]
        for i in rng.permutation(self.L):
            if rng.random() < 0.5:
                r = int(rng.integers(self.R))
                if self.fc[i, r] <= left:
                    x[i * self.R + r] = 1; left -= self.fc[i, r]
        return x

    def initial_sample(self, p, rng, n_warm=10):
        out = [self.best_response(p, [np.zeros(self.n, int)], [1.0])]          # x_LB
        for _ in range(n_warm):
            k = int(rng.integers(1, 4))
            out.append(self.best_response(p, [self.random_strategy(1 - p, rng) for _ in range(k)],
                                          rng.dirichlet(np.ones(k))))
        return out

    def pricer(self, p, K=8, mode="bucket", max_configs=5000):
        """mode "bucket": bucketed relaxation for every customer.  mode "local": local-consistency relaxation for
        every customer whose local configurations (for both players) number at most max_configs, bucketed
        relaxation with K buckets for the others.  Both are sound, so the mixture is sound."""
        return CFLDPricer(self, p, K, 0 if mode == "bucket" else max_configs)

    def local_configs(self, p, j, limit=50_000):
        """Locations in range of customer j and all assignments of none/one design to them within B^p."""
        locs = sorted({col // self.R for col in np.nonzero(self.U[j])[0]})
        out = []
        cur = [-1] * len(locs)

        def rec(k, left):
            if len(out) > limit:
                raise RuntimeError(f"customer {j}: more than {limit} local configurations")
            if k == len(locs):
                out.append(tuple(cur)); return
            rec(k + 1, left)
            for r in range(self.R):
                c = self.fc[locs[k], r]
                if c <= left:
                    cur[k] = r; rec(k + 1, left - c); cur[k] = -1
        rec(0, self.B[p])
        return locs, out


def _buckets(lo, hi, K):
    """Bucket 0 = {0}; buckets 1..K geometric on [lo, hi]."""
    if hi <= lo * (1 + 1e-12):
        e = np.array([lo, hi])
    else:
        e = np.geomspace(lo, hi, K + 1)
    los = np.r_[0.0, e[:-1]]; his = np.r_[0.0, e[1:]]
    return los, his


class CFLDPricer:
    """Outer relaxation of PR^p(S), built customer by customer (see the module docstring).

    Bucketed block for customer j: as described in the module docstring.

    Local block for customer j (tighter).  Let N(j) be the locations in range of j.  A local configuration assigns
    to every location in N(j) no facility or one design, within the budget.  The competitor's belief enters
    through nu_{jc} = Pr_mu(y restricted to N(j) = c), the player's own choice through binaries
    zeta_{jc'} = [x restricted to N(j) = c'].  The expected payoff term of customer j is then exact for x,
        w_j sum_{c'} zeta_{jc'} sum_c h(A_j(c'), A^q_j(c)) nu_{jc},
    and for every sampled s, w_j sum_c h(A_j(s), A^q_j(c)) nu_{jc}.  The relaxation is only in the constraints on
    nu: nu_j is a distribution whose location-design marginals equal ybar restricted to N(j), and ybar lies in the
    linear programming relaxation of the competitor's strategy set.  These hold for every belief, so the block
    is sound.  Configurations with equal attraction are merged in the products."""

    def __init__(self, game, p, K, max_configs):
        self.game, self.p, self.K = game, p, K
        q = 1 - p
        g = game
        m = new_model()
        self.x = m.addMVar(g.n, vtype=GRB.BINARY)
        g._strategy_constraints(m, self.x, p)
        yb = m.addMVar(g.n, lb=0.0, ub=1.0)                                    # ybar = E_mu[y]
        g._strategy_constraints(m, yb, q)
        self.m, self.yb = m, yb
        self.blocks, terms = [], []                                            # blocks[j] = (rhs_values, m_j)
        self.n_local = 0
        for j in range(g.L):
            local = None
            if max_configs > 0:
                try:
                    local = (g.local_configs(q, j, max_configs), g.local_configs(p, j, max_configs))
                except RuntimeError:
                    local = None
            if local is not None:
                self.n_local += 1
                terms += self._local_block(j, *local)
            else:
                terms += self._bucket_block(j)
        self.val_x = gp.quicksum(terms)
        self.t = m.addVar(lb=-1e6, ub=1e6)
        m.setObjective(self.t, GRB.MAXIMIZE)

    def _bucket_block(self, j):
        g, m, yb, K = self.game, self.m, self.yb, self.K
        idx = np.nonzero(g.U[j])[0]
        uj = g.U[j, idx]
        per_loc = {}
        for t, col in enumerate(idx):
            per_loc[col // g.R] = max(per_loc.get(col // g.R, 0.0), uj[t])
        amax = float(sum(per_loc.values()))
        alo, ahi = _buckets(float(uj.min()), amax, K)                          # competitor buckets
        mj = m.addMVar(len(alo), lb=0.0, ub=1.0)
        m.addConstr(mj.sum() == 1)
        Aq = uj @ yb[idx]
        m.addConstr(alo @ mj <= Aq); m.addConstr(Aq <= ahi @ mj)
        m.addConstr(1 - mj[0] <= yb[idx].sum())
        self.blocks.append((ahi, mj))                                          # lower bound for sampled s uses hi
        blo, bhi = _buckets(float(uj.min()), amax, K)                          # own buckets (u shared)
        z = m.addMVar(len(blo), vtype=GRB.BINARY)
        m.addConstr(z.sum() == 1)
        Ap = uj @ self.x[idx]
        m.addConstr(Ap <= bhi @ z); m.addConstr(Ap >= blo @ z)
        terms = []
        for l in range(1, len(blo)):
            El = h(np.full(len(alo), bhi[l]), alo) @ mj                        # upper bound of h for bucket pair
            W = m.addVar(lb=0.0, ub=1.0)
            m.addConstr(W <= z[l]); m.addConstr(W <= El); m.addConstr(W >= El - (1 - z[l]))
            terms.append(g.w[j] * W)
        return terms

    def _local_block(self, j, opp, own):
        g, m, yb = self.game, self.m, self.yb
        locs, confs = opp
        nu = m.addMVar(len(confs), lb=0.0, ub=1.0)
        m.addConstr(nu.sum() == 1)
        for k, i in enumerate(locs):
            for r in range(g.R):
                sel = [c for c, conf in enumerate(confs) if conf[k] == r]
                m.addConstr(gp.quicksum(nu[c] for c in sel) == yb[i * g.R + r])
        aq = np.array([sum(g.U[j, i * g.R + conf[k]] for k, i in enumerate(locs) if conf[k] >= 0) for conf in confs])
        aval, ainv = np.unique(np.round(aq, 12), return_inverse=True)
        mj = m.addMVar(len(aval), lb=0.0, ub=1.0)                             # distribution of A^q_j
        for v in range(len(aval)):
            m.addConstr(mj[v] == gp.quicksum(nu[c] for c in np.where(ainv == v)[0]))
        self.blocks.append((aval, mj))
        locs_p, confs_p = own
        zeta = m.addMVar(len(confs_p), vtype=GRB.BINARY)
        m.addConstr(zeta.sum() == 1)
        for k, i in enumerate(locs_p):
            for r in range(g.R):
                sel = [c for c, conf in enumerate(confs_p) if conf[k] == r]
                m.addConstr(gp.quicksum(zeta[c] for c in sel) == self.x[i * g.R + r])
        ap = np.array([sum(g.U[j, i * g.R + conf[k]] for k, i in enumerate(locs_p) if conf[k] >= 0) for conf in confs_p])
        bval, binv = np.unique(np.round(ap, 12), return_inverse=True)
        terms = []
        for v in range(len(bval)):
            if bval[v] <= 0:
                continue
            zv = gp.quicksum(zeta[c] for c in np.where(binv == v)[0])          # 0/1: own attraction equals bval[v]
            Ev = h(np.full(len(aval), bval[v]), aval) @ mj
            W = m.addVar(lb=0.0, ub=1.0)
            m.addConstr(W <= zv); m.addConstr(W <= Ev); m.addConstr(W >= Ev - (1 - zv))
            terms.append(g.w[j] * W)
        return terms

    def add_sample(self, s):
        g = self.game
        nogood(self.m, self.x, s)
        As = g.attraction([s])[0]
        expr = [g.w[j] * (h(np.full(len(vals), As[j]), vals) @ mj) for j, (vals, mj) in enumerate(self.blocks)]
        self.m.addConstr(self.val_x - gp.quicksum(expr) >= self.t)

    def solve(self, keys, tl):
        m = self.m
        m.Params.TimeLimit = max(0.0, tl())
        out = pricing_outcome(m, self.t)
        if out != "feasible":
            return None, out == "infeasible"
        return np.round(self.x.X).astype(int), True
