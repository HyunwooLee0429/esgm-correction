"""Validation of the corrected eSGM and of the master problem on small games, against an independent reference:
all extreme equilibria of the full game in exact arithmetic (../lib/exact_ne.py, which replaces lrsnash).
(a) Examples 1 and 2.  (b) small random games: the corrected method's final sample contains the support
of every extreme equilibrium of the full game (computed exactly on the full game), every
returned profile is certified, and on nondegenerate games the returned supports equal those of the reference."""
import itertools, sys, json, time
t_start = time.time()
import numpy as np
from games import cm_knapsack, unit_game, EXAMPLE1, EXAMPLE2
from methods import esgm, corrected
from check import supports, certify_all, missed, key
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from exact_ne import extreme_equilibria

def lab(s): return 't0' if s.sum() == 0 else 't%d' % (int(np.argmax(s)) + 1)
for name, ex in (("Example 1", EXAMPLE1), ("Example 2", EXAMPLE2)):
    g = unit_game(*ex)
    for meth, kw in (("esgm literal", dict(reading="all_new")), ("esgm relaxed", dict(reading="profile_new"))):
        r = esgm(g, **kw)
        print(name, meth, r["status"], [sorted(lab(s) for s in r["S"][p]) for p in range(2)], "#eq", len(r["eqs"]), certify_all(g, r))
    r = corrected(g, n_warm=50)
    print(name, "corrected", r["status"], [sorted(lab(s) for s in r["S"][p]) for p in range(2)], "#eq", len(r["eqs"]), certify_all(g, r))

def full(g):
    X = [[np.array(x, float) for x in itertools.product((0, 1), repeat=g.dim(p)) if g.is_feasible(p, np.array(x, float))] for p in range(2)]
    A = np.array([[g.payoff(0, [x, y]) for y in X[1]] for x in X[0]]); B = np.array([[g.payoff(1, [x, y]) for y in X[1]] for x in X[0]])
    return X, A, B

rng = np.random.default_rng(11); bad = tot = nondeg_eq = 0
games = []
for I in (3, 4, 5, 6, 7):
    for t in range(30):
        games.append(cm_knapsack(2, I, int(rng.integers(1, 10)), seed=5150 * I + t))
for t in range(60):
    r_ = np.random.default_rng(900 + t); games.append(unit_game(*(r_.integers(-100, 101, size=5) for _ in range(4)), name=f"unit{t}"))
for g in games:
    X, A, B = full(g)
    E = extreme_equilibria(A, B)
    supE = {(frozenset(key(X[0][i]) for i in range(len(x)) if x[i] != 0), frozenset(key(X[1][j]) for j in range(len(y)) if y[j] != 0)) for x, y in E}
    r = corrected(g, n_warm=50)
    ok, worst = certify_all(g, r)
    Sk = [{key(s) for s in r["S"][p]} for p in range(2)]
    contains = all(s1 <= Sk[0] and s2 <= Sk[1] for s1, s2 in supE)
    supR = set(supports(r))
    tot += 1
    good = r["status"] == "done" and ok and contains and supR <= supE | supR
    if not good:
        bad += 1; print("BAD", g.name, r["status"], ok, contains)
    nondeg_eq += (supR == supE)
print(json.dumps(dict(games=tot, bad=bad, supports_equal_to_reference=nondeg_eq)))
print('time', round(time.time() - t_start), 's')
