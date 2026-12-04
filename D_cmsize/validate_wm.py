"""Validation of the corrected eSGM-WM (methods.corrected_wm) against exact arithmetic (../lib/exact_ne.py).

Reference.  For two players the set of equilibria is a finite union of maximal Nash subsets; each is a product
of two polytopes whose vertices are extreme equilibria, and the welfare x^T (A + B) y is bilinear, so on each
product it is maximized at a pair of vertices.  Hence the maximal welfare over all equilibria equals the
maximal welfare over the extreme equilibria, which exact_ne computes in rational arithmetic.

(a) Example 1 of the note: corrected_wm returns e_3, with total payoff 637/76.
(b) The 210 small games of validate_small.py (same generators and seeds): the welfare of the profile returned
    by corrected_wm equals the maximal welfare over the exact extreme equilibria, and the profile is certified
    against the full action sets (best-response MILPs).
(c) For information: in how many of these games the eSGM-WM of CM, as implemented in ipgsolve
    (ipgsolve.esgm.solve_esgm with welfare=True, relaxed reading), ends below that maximum."""
import itertools, json, os, sys, time
from fractions import Fraction
t_start = time.time()
import numpy as np
from games import cm_knapsack, unit_game, EXAMPLE1
from methods import corrected_wm
from check import certify_all
from ipgsolve.esgm import solve_esgm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from exact_ne import extreme_equilibria

TOL = 1e-6


def full(g):
    X = [[np.array(x, float) for x in itertools.product((0, 1), repeat=g.dim(p)) if g.is_feasible(p, np.array(x, float))] for p in range(2)]
    A = np.array([[g.payoff(0, [x, y]) for y in X[1]] for x in X[0]]); B = np.array([[g.payoff(1, [x, y]) for y in X[1]] for x in X[0]])
    return X, A, B


def exact_max_welfare(A, B):
    E = extreme_equilibria(A, B)
    W = np.array([[Fraction(int(round(A[i, j] + B[i, j]))) for j in range(A.shape[1])] for i in range(A.shape[0])], dtype=object)
    vals = [sum(x[i] * y[j] * W[i, j] for i in range(len(x)) for j in range(len(y)) if x[i] and y[j]) for x, y in E]
    k = max(range(len(E)), key=lambda t: vals[t])
    return vals[k], E[k], E, vals


def welfare(g, r):
    """Total payoff of the single profile returned by corrected_wm, and that profile on the full action sets."""
    e = r["eqs"][0]
    xs = [sum(w * s for w, s in zip(e[p], r["S"][p])) for p in range(2)]
    return sum(g.payoff(p, xs) for p in range(2)), e


def on_full(X, r, e):
    """Probability vectors of the returned profile indexed by the full action sets X."""
    out = []
    for p in range(2):
        idx = {tuple(np.round(x).astype(int)): i for i, x in enumerate(X[p])}
        v = np.zeros(len(X[p]))
        for w, s in zip(e[p], r["S"][p]):
            v[idx[tuple(np.round(s).astype(int))]] += w
        out.append(v)
    return out


# (a) Example 1
g = unit_game(*EXAMPLE1, name="Example 1")
X, A, B = full(g)
wstar, estar, E, vals = exact_max_welfare(A, B)
r = corrected_wm(g, n_warm=50)
w, e = welfare(g, r)
ok, worst = certify_all(g, r)
xf = on_full(X, r, e)
same = all(np.allclose(xf[p], np.array(estar[p], float), atol=1e-7) for p in range(2))
lab = lambda s: 't0' if s.sum() == 0 else 't%d' % (int(np.argmax(s)) + 1)
show = lambda vec, Xp: {lab(Xp[i]): str(vec[i]) for i in range(len(vec)) if vec[i]}
print("Example 1: welfare of the extreme equilibria:", sorted(str(v) for v in vals))
print("Example 1: welfare-maximal equilibrium (exact):", show(estar[0], X[0]), show(estar[1], X[1]), "welfare", wstar)
print("Example 1 corrected_wm:", r["status"], "welfare %.12f" % w, "= 637/76:", abs(w - 637 / 76) < 1e-9,
      "| same profile as exact maximizer:", same, "| certified:", ok)
ex1_ok = r["status"] == "done" and ok and same and wstar == Fraction(637, 76) and abs(w - 637 / 76) < 1e-9

# (b), (c) the 210 small games of validate_small.py
rng = np.random.default_rng(11)
games = []
for I in (3, 4, 5, 6, 7):
    for t in range(30):
        games.append(cm_knapsack(2, I, int(rng.integers(1, 10)), seed=5150 * I + t))
for t in range(60):
    r_ = np.random.default_rng(900 + t); games.append(unit_game(*(r_.integers(-100, 101, size=5) for _ in range(4)), name=f"unit{t}"))
bad = below_cm = cm_unfinished = 0; worst_gap = 0.0
for g in games:
    X, A, B = full(g)
    wstar = float(exact_max_welfare(A, B)[0])
    r = corrected_wm(g, n_warm=50)
    ok, _ = certify_all(g, r)
    w = welfare(g, r)[0] if r["eqs"] else -np.inf
    gap = abs(w - wstar) / max(1.0, abs(wstar))
    worst_gap = max(worst_gap, gap if np.isfinite(gap) else np.inf)
    if not (r["status"] == "done" and ok and gap <= TOL):
        bad += 1; print("BAD", g.name, r["status"], ok, w, wstar)
    cm = solve_esgm(g, time_limit=600.0, welfare=True, reading="profile_new")
    wcm = cm.stats.get("welfare")
    if cm.status != "NE" or wcm is None:
        cm_unfinished += 1
    elif wcm < wstar - TOL * max(1.0, abs(wstar)):
        below_cm += 1
print(json.dumps(dict(example1_ok=bool(ex1_ok), games=len(games), bad=bad, max_rel_gap=worst_gap,
                      cm_esgm_wm_below_max=below_cm, cm_esgm_wm_unfinished=cm_unfinished)))
print('time', round(time.time() - t_start), 's')
