"""Our implementation of eSGM and eSGM-WM (Crönert and Minner, "Equilibrium identification and
selection in finite games", Operations Research 2024; Crönert's dissertation, TU München 2022,
Chapter 3), written from the published description.  The authors' code is not public.

The method (their Sections 3.2.2 and 3.2.4, Figure 3.3):

  master         all Nash equilibria of the sampled game by MIP-Nash (Sandholm, Gilpin, Conitzer
                 2005) without objective; eSGM-WM maximises welfare in the sampled game instead
  subproblem I   for every sampled equilibrium and every player, a best response among the
                 strategies NOT yet sampled that does at least as well as the equilibrium (3.18)-(3.19)
  subproblem II  all 'candidate equilibria': pure profiles with every player's strategy outside the
                 sample, such that no player gains by moving to a sampled strategy (3.21)-(3.22),
                 enumerated with the cuts (3.24)-(3.25); eSGM-WM also asks for welfare at least that
                 of the sampled equilibria (3.46)
  stop           when both subproblems return nothing

Choices the description leaves open, and what we do:
  * the player p-hat whose payoff subproblem II maximises (3.23): every player in turn, and the
    reading of (3.22) for more than two players (see _candidates);
  * numerical tolerances: 1e-9 in the models, payoff comparisons at 1e-7;
  * the big-M of MIP-Nash (3.16): Gurobi indicator constraints instead;
  * for payoffs of the form c.x + sum_k x_k' Q x, expected payoffs in the sampled game are linear in
    the other players' probabilities (the game is polymatrix), so the master is a MILP for any number
    of players, where the general formulation (3.12) has degree n-1.  This favours the method.

Binary strategy sets and payoffs linear in the own strategy only."""
from __future__ import annotations

import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from ._shared import Result
from .game import MixedProfile
from ._shared import polymatrix_payoffs
from .oracle import env

TOL = 1e-7


def _nogood(m, x, s):
    """x != s for binary vectors."""
    s = np.asarray(s)
    m.addConstr(gp.quicksum(1 - x[j] for j in np.where(s > 0.5)[0]) + gp.quicksum(x[j] for j in np.where(s < 0.5)[0]) >= 1)


def _master(game, S, welfare, tl, max_eq=10_000):
    """Equilibria of the sampled game: all of them (one per support), or one of maximal welfare.
    Not used by ../methods.py, which uses ../master.py instead: in enumeration mode (welfare=False) the cut added
    after each equilibrium also excludes equilibria whose support contains the one just found.  In welfare mode it
    returns one welfare-maximal equilibrium of the sampled game and adds no cut (used by solve_esgm, the eSGM-WM
    of CM, in ../validate_wm.py, part (c))."""
    n = game.n
    a, P = polymatrix_payoffs(game, S)
    m = gp.Model(env=env())
    m.Params.Threads = 1; m.Params.FeasibilityTol = 1e-9; m.Params.IntFeasTol = 1e-9; m.Params.MIPGap = 1e-9
    phi = [m.addMVar(len(S[p]), lb=0.0, ub=1.0) for p in range(n)]
    b = [m.addMVar(len(S[p]), vtype=GRB.BINARY) for p in range(n)]
    pi = m.addMVar(n, lb=-GRB.INFINITY)
    for p in range(n):
        u = a[p] + sum(P[p][k] @ phi[k] for k in range(n) if k != p)        # linear: polymatrix
        e = m.addMVar(len(S[p]), lb=0.0)
        m.addConstr(phi[p].sum() == 1)
        m.addConstr(e == pi[p] - u)
        m.addConstr(phi[p] <= 1 - b[p])
        for s in range(len(S[p])):
            m.addGenConstrIndicator(b[p][s].item(), False, e[s].item() <= 0.0)   # played => zero regret
    if welfare:
        m.setObjective(pi.sum(), GRB.MAXIMIZE)
    out = []
    while len(out) < (1 if welfare else max_eq):
        m.Params.TimeLimit = max(0.0, tl())
        m.optimize()
        if m.Status == GRB.TIME_LIMIT and not (welfare and m.SolCount):
            return out, False
        if m.SolCount == 0:
            break
        pr = [np.maximum(phi[p].X, 0) for p in range(n)]
        pr = [w * (w > 1e-9) for w in pr]
        pr = [w / w.sum() for w in pr]
        out.append(pr)
        if welfare:
            return out, m.Status == GRB.OPTIMAL
        # exclude this support (equilibria with unique support, their Theorem 3.2)
        played = [(p, s) for p in range(n) for s in range(len(S[p])) if pr[p][s] > 0]
        m.addConstr(gp.quicksum(b[p][s].item() for p, s in played) >= 1)
    return out, True


def _best_unsampled(game, p, S_p, g, floor, tl):
    """Subproblem I: best strategy of p outside the sample with payoff >= floor, or None."""
    m = gp.Model(env=env())
    m.Params.Threads = 1; m.Params.MIPGap = 0.0; m.Params.IntFeasTol = 1e-9; m.Params.FeasibilityTol = 1e-9
    m.Params.TimeLimit = max(0.0, tl())
    x = m.addMVar(game.dim(p), vtype=GRB.BINARY)
    if game.A[p].size:
        m.addConstr(game.A[p] @ x <= game.b[p])
    for s in S_p:
        _nogood(m, x, s)
    m.addConstr(g @ x >= floor - TOL)
    m.setObjective(g @ x, GRB.MAXIMIZE)
    m.optimize()
    return np.round(x.X) if m.SolCount else None


def _candidates(game, S, welfare_floor, tl, reading="profile_new"):
    """Subproblem II: all candidate profiles, by repeated solves with the cuts (3.24)-(3.25).

    (3.22) asks for x^p outside S^p and x^{-p} outside S^{-p}; the description does not say how this
    is meant for a profile in which only some players' strategies are new.  Three readings:
      "all_new"            every player's strategy is new (the literal reading for all p at once);
      "own_and_other_new"  the strategy of p-hat is new and at least one other player's is;
      "profile_new"        at least one player's strategy is new (the profile is not in the sampled game).
    The first two stop at equilibria that are not welfare-maximal on small three-player games (the
    optimum can be a pure equilibrium in which a single player uses a new strategy), so the default
    is the third, the weakest condition and the only one under which the search can be exhaustive.
    The search is repeated with every player as p-hat in (3.23)."""
    n = game.n
    found, seen = [], set()
    for ph in range(n):
        m = gp.Model(env=env())
        m.Params.Threads = 1; m.Params.NonConvex = 2; m.Params.MIPGap = 0.0
        m.Params.IntFeasTol = 1e-9; m.Params.FeasibilityTol = 1e-9
        x = [m.addMVar(game.dim(p), vtype=GRB.BINARY) for p in range(n)]
        pay = []
        for p in range(n):
            if game.A[p].size:
                m.addConstr(game.A[p] @ x[p] <= game.b[p])
            pay.append(game.c[p] @ x[p] + gp.quicksum(x[k] @ game.Q[p][k] @ x[p] for k in range(n) if k != p))

        def no_gain(p, s):      # (3.21)/(3.25): p does not prefer s against the others' candidate strategies
            m.addConstr(pay[p] >= float(game.c[p] @ s) + gp.quicksum(x[k] @ (game.Q[p][k] @ s) for k in range(n) if k != p) - TOL)

        z = m.addMVar(n, vtype=GRB.BINARY)            # z_p = 1 only if x^p differs from every sampled strategy of p
        for p in range(n):
            for s in S[p]:
                s = np.asarray(s)
                m.addConstr(gp.quicksum(1 - x[p][j] for j in np.where(s > 0.5)[0])
                            + gp.quicksum(x[p][j] for j in np.where(s < 0.5)[0]) >= z[p])
                no_gain(p, s)                         # (3.21)
        if reading == "all_new":
            m.addConstr(z.sum() == n)
        elif reading == "own_and_other_new":
            m.addConstr(z[ph] == 1)
            m.addConstr(gp.quicksum(z[k] for k in range(n) if k != ph) >= 1)
        else:                                         # "profile_new": the profile is not in the sampled game
            m.addConstr(z.sum() >= 1)
        if welfare_floor is not None:
            m.addConstr(gp.quicksum(pay) >= welfare_floor - TOL)                 # (3.46)
        m.setObjective(pay[ph], GRB.MAXIMIZE)         # (3.23)
        while True:
            m.Params.TimeLimit = max(0.0, tl())
            m.optimize()
            if m.Status == GRB.TIME_LIMIT:
                return found, False
            if m.SolCount == 0:
                break
            xc = [np.round(x[p].X) for p in range(n)]
            key = tuple(tuple(v) for v in xc)
            if key not in seen:
                seen.add(key); found.append(xc)
            others = gp.quicksum(1 - x[p][j] if xc[p][j] > 0.5 else x[p][j]
                                 for p in range(n) if p != ph for j in range(game.dim(p)))
            m.addConstr(others >= 1)                  # (3.24): a different x_{-p-hat}
            for p in range(n):
                no_gain(p, xc[p])                     # (3.25)
    return found, True


def solve_esgm(game, time_limit=300.0, welfare=True, verbose=False, reading="profile_new"):
    """eSGM-WM (welfare=True) or eSGM (welfare=False).  status 'NE' means the method terminated by its
    own criteria; the returned profile is the welfare-best equilibrium found (stats['welfare'])."""
    if game.Qown is not None:
        raise NotImplementedError("payoffs linear in the own strategy only")
    t0 = time.perf_counter()
    tl = lambda: time_limit - (time.perf_counter() - t0)
    n = game.n
    zero = [np.zeros(game.dim(k)) for k in range(n)]
    S, keys = [[] for _ in range(n)], [set() for _ in range(n)]

    def add(p, s):
        k = tuple(np.round(s).astype(int))
        if k in keys[p]:
            return False
        keys[p].add(k); S[p].append(np.round(s)); return True

    for p in range(n):                                # x_LB: optimal strategies without competition
        g = game.gradient(p, zero)
        add(p, _best_unsampled(game, p, [], g, -np.inf, tl))
    stats = dict(rounds=0, candidates=0, best_responses=0, equilibria=0)
    best, best_w, done = None, -np.inf, False
    while tl() > 0:
        stats["rounds"] += 1
        eqs, ok = _master(game, S, welfare, tl)
        if not ok and not eqs:
            break
        stats["equilibria"] = len(eqs)
        profs = [MixedProfile([list(s) for s in S], pr) for pr in eqs]
        ws = [sum(game.expected_payoff(p, pf) for p in range(n)) for pf in profs]
        if not ok:
            break
        grew = False                                   # subproblem I
        for pf in profs:
            xs = pf.means()
            for p in range(n):
                g = game.gradient(p, xs)
                s = _best_unsampled(game, p, S[p], g, float(g @ xs[p]), tl)
                if s is not None and add(p, s):
                    grew = True; stats["best_responses"] += 1
        if tl() <= 0:
            break
        if grew:
            continue
        i = int(np.argmax(ws))                          # every sampled equilibrium is now an equilibrium of the game
        if ws[i] > best_w:
            best, best_w = profs[i], ws[i]
        cands, complete = _candidates(game, S, max(ws) if welfare else None, tl, reading)   # subproblem II
        stats["candidates"] += len(cands)
        for xc in cands:
            for p in range(n):
                grew |= add(p, xc[p])
        if verbose:
            print(f"round {stats['rounds']} |S|={[len(s) for s in S]} eq={len(eqs)} W={max(ws):.2f} cand={len(cands)}", flush=True)
        if not complete:
            break
        if not grew:
            done = True
            break
    stats.update(sample_sizes=[len(s) for s in S], welfare=best_w if best is not None else None)
    return Result("NE" if done else "time_limit", best, 0.0, time.perf_counter() - t0, stats["rounds"], stats)
