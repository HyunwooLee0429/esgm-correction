"""Independent certification of a mixed profile.

Checks (i) every support strategy is feasible and integral, (ii) probabilities
form a distribution, (iii) no player can improve its *expected* payoff by a
pure deviation (computed with a fresh MILP, and by full enumeration when the
strategy space is small).  Expected payoffs are computed from the support
directly (sum over joint supports is avoided via separability, which is
exact because players randomise independently)."""
from __future__ import annotations

import itertools

import numpy as np

from .oracle import BestResponseOracle


def certify(game, profile, tol=1e-6, enumerate_upto=16):
    n = game.n
    rep = {"ok": True, "regret": [], "method": []}
    for p in range(n):
        w = np.asarray(profile.probs[p])
        if np.any(w < -1e-12) or abs(w.sum() - 1) > 1e-9:
            rep["ok"] = False; rep["error"] = f"bad distribution p={p}"
        for wi, s in zip(w, profile.support[p]):
            # only strategies that are actually played must be feasible; solvers may list their
            # whole generated set with zero probabilities
            if wi > 1e-12 and not game.is_feasible(p, s):
                rep["ok"] = False; rep["error"] = f"infeasible support p={p}"
    xs = profile.means()
    for p in range(n):
        g = game.gradient(p, xs)
        # expected payoff = sum_s w_s u_p(s, mean_{-p}) (independence); the own-quadratic term, if any,
        # is averaged over p's support
        val = sum(w * game.pure_value(p, g, s) for w, s in zip(profile.probs[p], profile.support[p]))
        d = game.dim(p)
        if d <= enumerate_upto and np.all(game.integer[p]) and np.all(game.lb[p] == 0) and np.all(game.ub[p] == 1):
            best = -np.inf
            for bits in itertools.product((0.0, 1.0), repeat=d):
                x = np.array(bits)
                if game.is_feasible(p, x):
                    best = max(best, game.pure_value(p, g, x))
            rep["method"].append("enum")
        else:
            best = BestResponseOracle(game, p).solve(g)[1]
            rep["method"].append("milp")
        rep["regret"].append(best - val)
        if best - val > tol:
            rep["ok"] = False
    rep["max_regret"] = float(max(rep["regret"]))
    return rep


def _decompose_mean_highs(game, p, xbar, max_iter=20000, tol=1e-9, return_info=False):
    """Write a mean strategy xbar as a convex combination of feasible pure strategies of
    player p (column generation: phase-1 LP over sampled points, pricing by the MILP best
    response).  Returns (support, probs, residual) with residual = ||xbar - sum w s||_1.
    Used to certify solvers that report only means (e.g. ZERO's Cut-and-Play)."""
    from scipy.optimize import linprog
    xbar = np.asarray(xbar, float)
    d = game.dim(p)
    orc = BestResponseOracle(game, p)
    pts = [orc.solve(xbar - 0.5)[0], orc.solve(-np.ones(d))[0]]
    why = "iteration_cap"
    for _ in range(max_iter):
        S = np.array(pts).T                                   # d x K
        K = S.shape[1]
        # min 1'(e+ + e-)  s.t.  S w + e+ - e- = xbar,  1'w = 1,  w, e >= 0
        Aeq = np.vstack([np.hstack([S, np.eye(d), -np.eye(d)]),
                         np.hstack([np.ones((1, K)), np.zeros((1, 2 * d))])])
        beq = np.concatenate([xbar, [1.0]])
        cost = np.concatenate([np.zeros(K), np.ones(2 * d)])
        lp = linprog(cost, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
        w = lp.x[:K]
        if lp.fun <= tol:
            why = "in_hull"
            break
        y, mu = lp.eqlin.marginals[:d], lp.eqlin.marginals[d]
        # reduced cost of column s is -(y.s + mu): it improves iff y.s + mu > 0
        s, val = orc.solve(y)
        if val + mu <= 1e-12:
            why = "outside_hull"
            break
        if any(np.array_equal(s, q) for q in pts):
            why = "duplicate"
            break
        pts.append(s)
    keep = w > 1e-12
    sup = [pts[i] for i in np.where(keep)[0]]
    probs = w[keep] / w[keep].sum()
    resid = float(np.abs(xbar - sum(q * s for q, s in zip(probs, sup))).sum())
    if return_info:
        return sup, probs, resid, why
    return sup, probs, resid


def decompose_mean(game, p, xbar, max_iter=20000, tol=1e-9, return_info=False):
    """Same column generation as _decompose_mean_highs (which re-solves the phase-1 LP from
    scratch each round, too slow at m >= 200), on ONE persistent Gurobi LP: each priced
    column is added in place and the LP is re-optimised warm by primal simplex."""
    import gurobipy as gp
    from gurobipy import GRB
    from .oracle import env
    if game.has_own(p):
        raise NotImplementedError("mean decomposition prices with a linear objective; the oracle of a "
                                  "game with an own-quadratic term is not linear")
    xbar = np.asarray(xbar, float)
    d = game.dim(p)
    orc = BestResponseOracle(game, p)
    m = gp.Model(env=env())
    m.Params.Threads = 1
    m.Params.Method = 0                    # primal simplex: stays warm when columns are added
    m.Params.FeasibilityTol = 1e-9
    m.Params.OptimalityTol = 1e-9
    ep = m.addMVar(d, lb=0.0, obj=1.0)
    em = m.addMVar(d, lb=0.0, obj=1.0)
    rows = m.addConstr(ep - em == xbar)
    conv = m.addConstr(gp.LinExpr() == 1.0)
    rl = rows.tolist()
    pts, wv = [], []

    def add(s):
        nz = np.nonzero(s)[0]
        col = gp.Column([float(s[i]) for i in nz] + [1.0], [rl[i] for i in nz] + [conv])
        wv.append(m.addVar(lb=0.0, obj=0.0, column=col))
        pts.append(s)

    add(orc.solve(xbar - 0.5)[0])
    s2 = orc.solve(-np.ones(d))[0]
    if not np.array_equal(s2, pts[0]):
        add(s2)
    why = "iteration_cap"
    for _ in range(max_iter):
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            why = f"lp_status_{m.Status}"
            break
        if m.ObjVal <= tol:
            why = "in_hull"
            break
        y = np.array([c.Pi for c in rl]); mu = conv.Pi
        # reduced cost of column s is -(y.s + mu): it improves iff y.s + mu > 0
        s, val = orc.solve(y)
        if val + mu <= 1e-12:
            why = "outside_hull"
            break
        if any(np.array_equal(s, q) for q in pts):
            why = "duplicate"
            break
        add(s)
    w = np.array([v.X for v in wv])
    keep = w > 1e-12
    sup = [pts[i] for i in np.where(keep)[0]]
    probs = w[keep] / w[keep].sum()
    resid = float(np.abs(xbar - sum(q * s for q, s in zip(probs, sup))).sum())
    if return_info:
        return sup, probs, resid, why
    return sup, probs, resid


def certify_means(game, means, tol=1e-6):
    """Certify a profile given only by mean strategies: decompose every mean into feasible
    pure strategies, then run certify on the decomposed (exactly convex) profile."""
    from .game import MixedProfile
    sup, pr, res, whys = [], [], [], []
    for p in range(game.n):
        s, w, r, why = decompose_mean(game, p, means[p], return_info=True)
        sup.append(s); pr.append(w); res.append(r); whys.append(why)
    prof = MixedProfile(sup, pr)
    rep = certify(game, prof, tol=tol)
    rep["decomposition_residual"] = max(res)
    rep["decomposition"] = whys
    # regret of the reported means themselves (ignores whether they lie in conv X_p)
    raw = []
    for p in range(game.n):
        g = game.gradient(p, means)
        raw.append(BestResponseOracle(game, p).solve(g)[1] - float(g @ means[p]))
    rep["raw_regret"] = float(max(raw))
    rep["profile"] = prof
    return rep
