"""Constructing games such as Example 1 by linear programming (e-companion, "Constructing such examples").

Three items and unit budgets, so each player chooses t0 (no item) or one item t1, t2, t3, and
    Pi^1(t_i, t_j) = v^1_i + c^12_i [i = j],   Pi^2(t_i, t_j) = v^2_j + c^21_j [i = j],   Pi(t0, .) = 0.
The unknowns are the 12 integers (v^1, c^12, v^2, c^21) in [-100, 100]. We fix the structure of Example 1:
  * x_LB = (t2, t3); iteration 1 adds t3 for player 1 and t2 for player 2 and nothing else (also when
    subproblem II runs in this iteration); iteration 2 at S = {t2,t3} x {t2,t3} has the unique sampled
    equilibrium e1 = (t3, t2), subproblem I is empty and no pure profile outside S satisfies CM (21);
  * Proposition 2: S is closed under rational behavior (in the strong form used in its proof), and the
    per-player variant cannot add t0 or t1 of player 2 or t0 of player 1;
  * target equilibria e2 = (a t1 + (1-a) t3, b t1 + (1-b) t2) and e3 = (g t1 + (1-g) t3, d t1 + (1-d) t3)
    with fixed probabilities (indifference on the support, strictly worse outside it);
  * G1: t1 of player 2 is not a best response to any pure strategy of player 1;
  * G3: t1 of player 1 is a best response to t1 of player 2 among {t1, t2, t3}, but (t1, t1) violates
    CM (21) for player 2;
  * Pareto: e3 gives both players more than e1 and e2;
  * Remark 1 (ii): from the singleton sample {t3} x {t1}, subproblem I adds t1 for player 1 and t2 for player 2.
Conditions of the form "some comparison fails" are disjunctions; for each we fix the comparison that is
required to fail (CHOICES). Every other strict inequality has margin at least 1, and every
"at least" comparison of the trace is also required with margin 1. Among the feasible integer parameter vectors, the
mixed-integer program minimizes the sum of absolute values. The strict inequalities of the target equilibria
(strategies outside the supports are strictly worse) are required with margin EQ_MARGIN = 1/3 instead of 1. The resulting game is then checked exactly:
nondegeneracy, exactly three equilibria, the eSGM from x_LB under both readings of CM (22) and both orders
of the subproblems (all solutions and maximizers only), the per-player variant, and the witness.

Usage: python ex1_construct_lp.py   (a search over probabilities in {1/3, 1/2, 2/3}; Example 1 is the solution with the
       smallest sum of absolute values)
"""
import itertools
import os
import sys
from fractions import Fraction as F

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from small import build, nondegenerate, esgm_max, esgm_pp   # noqa: E402
from knap import lrs_eq, esgm, supp                           # noqa: E402

N = 12                        # theta = (v1[0..2], c1[0..2], v2[0..2], c2[0..2]); item k is index k-1
V1, C1, V2, C2 = 0, 3, 6, 9
EXAMPLE1 = np.array([-1, 2, 1, 6, -2, 6, 0, 1, 4, 3, 4, -6], float)      # Example 1 of the note
EQ_MARGIN = 1 / 3            # margin of the strict inequalities of the target equilibria
EXAMPLE1_PROBS = (F(1, 3), F(1, 3), F(2, 3), F(2, 3))
# Each condition "some comparison fails" is a disjunction. We fix which comparison fails; the options of each
# condition are listed in build_system (player 1's comparisons with the sampled strategies first, then
# player 2's), and CHOICES gives the index of the option that is required to fail.
CHOICES = {
    'it1 (21) fails at (0,0)': 1,
    'it1 (21) fails at (0,1)': 0,
    'it1 (21) fails at (0,2)': 1,
    'it1 (21) fails at (0,3)': 0,
    'it1 (21) fails at (1,0)': 0,
    'it1 (21) fails at (1,1)': 1,
    'it1 (21) fails at (1,2)': 1,
    'it1 (21) fails at (1,3)': 0,
    'it1 (21) fails at (2,0)': 1,
    'it1 (21) fails at (2,1)': 1,
    'it1 (21) fails at (3,0)': 0,
    'it1 (21) fails at (3,1)': 0,
    'it2 (21) fails at (0,0)': 3,
    'it2 (21) fails at (0,1)': 0,
    'it2 (21) fails at (0,2)': 1,
    'it2 (21) fails at (0,3)': 1,
    'it2 (21) fails at (1,0)': 0,
    'it2 (21) fails at (1,1)': 3,
    'it2 (21) fails at (1,2)': 1,
    'it2 (21) fails at (1,3)': 1,
    'it2 (21) fails at (2,0)': 2,
    'it2 (21) fails at (2,1)': 2,
    'it2 (21) fails at (3,0)': 2,
    'it2 (21) fails at (3,1)': 0,
    'G1/P2b p2 t0 vs t0': 1,
    'G1/P2b p2 t1 vs t0': 1,
    'G1/P2b p2 t0 vs t1': 1,
    'G1/P2b p2 t1 vs t1': 1,
    'G1/P2b p2 t0 vs t2': 0,
    'G1/P2b p2 t1 vs t2': 0,
    'G1/P2b p2 t0 vs t3': 0,
    'G1/P2b p2 t1 vs t3': 0,
    'P2b p1 t0 vs t0': 0,
    'P2b p1 t0 vs t1': 0,
    'P2b p1 t0 vs t2': 1,
    'P2b p1 t0 vs t3': 1,
    'G3 (t1,t1) fails for p2': 1,
}


def e(k):
    z = np.zeros(N); z[k] = 1.0; return z


def A(i, j):                  # payoff of player 1 at (t_i, t_j), as a coefficient vector in theta
    if i == 0: return np.zeros(N)
    return e(V1 + i - 1) + (e(C1 + i - 1) if i == j else 0)


def B(i, j):                  # payoff of player 2 at (t_i, t_j)
    if j == 0: return np.zeros(N)
    return e(V2 + j - 1) + (e(C2 + j - 1) if i == j else 0)


class System:
    """Rows r with r . theta >= lo (inequalities) and r . theta = 0 (equalities)."""
    def __init__(self, margin=1.0):
        self.G, self.lo, self.E, self.names = [], [], [], []
        self.m = margin

    def gt(self, r, name, margin=None):          # r . theta >= margin
        self.G.append(r); self.lo.append(self.m if margin is None else margin); self.names.append(name)

    def eq(self, r):
        self.E.append(r)

    def some_fails(self, options, name):
        """At least one r in options with r . theta >= margin; we require the option CHOICES[name]."""
        self.gt(options[CHOICES[name]], name)


def build_system(probs, margin=1.0):
    a, b, g, d = [float(p) for p in probs]
    s = System(margin)
    # x_LB = (t2, t3)
    for k in (1, 3): s.gt(A(2, 0) - A(k, 0), f'xLB p1 t2>t{k}')
    s.gt(A(2, 0), 'xLB p1 t2>t0')
    for k in (1, 2): s.gt(B(0, 3) - B(0, k), f'xLB p2 t3>t{k}')
    s.gt(B(0, 3), 'xLB p2 t3>t0')
    # iteration 1, S = {t2} x {t3}, equilibrium (t2, t3)
    s.gt(A(3, 3) - A(2, 3), 'it1 add t3 (p1)')
    for k in (0, 1): s.gt(A(2, 3) - A(k, 3), f'it1 not t{k} (p1)')
    s.gt(B(2, 2) - B(2, 3), 'it1 add t2 (p2)')
    for k in (0, 1): s.gt(B(2, 3) - B(2, k), f'it1 not t{k} (p2)')
    S1, S2 = {2}, {3}
    for i, j in itertools.product(range(4), range(4)):     # subproblem II in iteration 1 adds no t0, t1
        if (i in S1 and j in S2) or not (i in (0, 1) or j in (0, 1)): continue
        s.some_fails([A(t, j) - A(i, j) for t in S1] + [B(i, t) - B(i, j) for t in S2], f'it1 (21) fails at ({i},{j})')
    # iteration 2, S = {t2, t3}^2
    s.gt(A(3, 2) - A(2, 2), 'it2 t3>t2 vs t2 (p1)'); s.gt(B(3, 2) - B(3, 3), 'it2 BR of p2 to t3 is t2')
    for k in (0, 1):
        s.gt(A(3, 2) - A(k, 2), f'it2 subI empty p1 t{k}'); s.gt(B(3, 2) - B(3, k), f'it2 subI empty p2 t{k}')
    S1, S2 = {2, 3}, {2, 3}
    for i, j in itertools.product(range(4), range(4)):
        if i in S1 and j in S2: continue
        s.some_fails([A(t, j) - A(i, j) for t in S1] + [B(i, t) - B(i, j) for t in S2], f'it2 (21) fails at ({i},{j})')
    # Proposition 2(a): one sampled strategy beats each unsampled one against every sampled pure strategy
    for x in (0, 1):
        s_best = 3                                         # t3 beats t0 and t1 of player 1
        for y in S2:
            for yy in S2: s.gt(A(s_best, y) - A(x, yy), f'CURB p1 t{x}')
    for y in (0, 1):
        s_best = 2                                         # t2 beats t0 and t1 of player 2
        for x in S1:
            for xx in S1: s.gt(B(x, s_best) - B(xx, y), f'CURB p2 t{y}')
    # Proposition 2(b) and G1: against every pure strategy of the competitor, t0 and t1 of player 2 and t0
    # of player 1 are worse than some strategy in {t2, t3}
    for x in range(4):
        for y in (0, 1): s.some_fails([B(x, t) - B(x, y) for t in (2, 3)], f'G1/P2b p2 t{y} vs t{x}')
    for y in range(4): s.some_fails([A(t, y) - A(0, y) for t in (2, 3)], f'P2b p1 t0 vs t{y}')
    # G3
    for t in (2, 3): s.gt(A(1, 1) - A(t, 1), f'G3 p1 t1 vs t{t}')
    s.some_fails([B(1, t) - B(1, 1) for t in (2, 3)], 'G3 (t1,t1) fails for p2')
    # equilibria e2, e3: player 1 mixes t1, t3; player 2 mixes (t1, t2) in e2 and (t1, t3) in e3
    def u1(y):  return [sum(w * A(i, j) for j, w in y.items()) for i in range(4)]
    def u2(x):  return [sum(w * B(i, j) for i, w in x.items()) for j in range(4)]
    eqs = {'e2': ({1: a, 3: 1 - a}, {1: b, 2: 1 - b}), 'e3': ({1: g, 3: 1 - g}, {1: d, 3: 1 - d})}
    val = {}
    for name, (x, y) in eqs.items():
        U1, U2 = u1(y), u2(x)
        s.eq(U1[1] - U1[3])
        for i in (0, 2): s.gt(U1[1] - U1[i], f'{name} p1 t{i} worse', EQ_MARGIN if s.m > 0 else 0.0)
        sp = sorted(y)
        s.eq(U2[sp[0]] - U2[sp[1]])
        for j in set(range(4)) - set(sp): s.gt(U2[sp[0]] - U2[j], f'{name} p2 t{j} worse', EQ_MARGIN if s.m > 0 else 0.0)
        val[name] = (U1[1], U2[sp[0]])
    val['e1'] = (A(3, 2), B(3, 2))
    for p in (0, 1):
        for other in ('e1', 'e2'): s.gt(val['e3'][p] - val[other][p], f'Pareto p{p + 1} e3>{other}')
    # Remark 1 (ii): from {t3} x {t1}, add t1 for player 1 and t2 for player 2
    s.gt(A(1, 1) - A(3, 1), 'witness p1 adds t1'); s.gt(B(3, 2) - B(3, 1), 'witness p2 adds t2')
    return s


def solve(s, bound=100):
    G = np.array(s.G); E = np.array(s.E)
    # theta = tp - tm, minimize sum(tp + tm)
    nv = 2 * N
    Gx = np.hstack([G, -G]); Ex = np.hstack([E, -E])
    cons = [LinearConstraint(Gx, np.array(s.lo), np.inf), LinearConstraint(Ex, 0, 0)]
    res = milp(np.ones(nv), constraints=cons, integrality=np.ones(nv), bounds=Bounds(0, bound))
    if res.status != 0: return None
    x = np.round(res.x); return x[:N] - x[N:]


def check(theta, probs):
    """Exact checks of the roles on the constructed game."""
    v = [theta[V1:V1 + 3].astype(int).tolist(), theta[V2:V2 + 3].astype(int).tolist()]
    c = [theta[C1:C1 + 3].astype(int).tolist(), theta[C2:C2 + 3].astype(int).tolist()]
    X, Am, Bm = build(v, c, [[1, 1, 1]] * 2, [1, 1])
    lab = lambda z: 0 if sum(z) == 0 else list(z).index(1) + 1
    idx = [{lab(z): k for k, z in enumerate(X[p])} for p in range(2)]
    E = lrs_eq(Am, Bm)
    nd, _ = nondegenerate(Am, Bm)
    i0, j0 = idx[0][2], idx[1][3]
    miss = lambda S1, S2: sum(1 for z in E if not (supp(z[0]) <= S1 and supp(z[1]) <= S2))
    runs = {f'{o},{cd}': miss(*esgm(Am, Bm, {i0}, {j0}, o, cd)[:2]) for o in ('fig1', 'concurrent') for cd in ('literal', 'relaxed')}
    runs.update({f'max {o},{cd}': miss(*esgm_max(Am, Bm, {i0}, {j0}, o, cd)) for o in ('fig1', 'concurrent') for cd in ('literal', 'relaxed')})
    runs['per-player'] = miss(*esgm_pp(Am, Bm, {i0}, {j0}))
    wit = esgm(Am, Bm, {idx[0][3]}, {idx[1][1]}, 'fig1', 'literal')
    sup = sorted((tuple(sorted(lab(X[0][i]) for i in supp(z[0]))), tuple(sorted(lab(X[1][j]) for j in supp(z[1])))) for z in E)
    return dict(v=v, c=c, n_eq=len(E), nondegenerate=nd, supports=sup, misses=runs,
                witness_missed=miss(*wit[:2]))


def report(theta, probs):
    r = check(theta, probs)
    ok = (r['n_eq'] == 3 and r['nondegenerate'] and all(m == 2 for m in r['misses'].values()))
    print(f"  v1={r['v'][0]} c12={r['c'][0]} v2={r['v'][1]} c21={r['c'][1]}  sum|.|={int(np.abs(theta).sum())} max|.|={int(np.abs(theta).max())}")
    print(f"  NE={r['n_eq']} nondegenerate={r['nondegenerate']} supports={r['supports']}")
    print(f"  missed from x_LB: {r['misses']}  witness run missed: {r['witness_missed']}  all roles: {ok}")
    return ok


if __name__ == '__main__':
    s = build_system(EXAMPLE1_PROBS, margin=0.0)
    G = np.array(s.G)
    print('Example 1 satisfies the system with its probabilities: smallest slack',
          float((G @ EXAMPLE1).min()), '| equalities hold:', bool(np.allclose(np.array(s.E) @ EXAMPLE1, 0)))
    grid = [F(1, 3), F(1, 2), F(2, 3)]
    found = []
    for probs in itertools.product(grid, repeat=4):
        th = solve(build_system(probs))
        if th is not None: found.append((int(np.abs(th).sum()), probs, th))
    print(f'Probabilities (a, b, g, d) in {{1/3, 1/2, 2/3}}^4: {len(found)} of 81 systems feasible; all solutions checked exactly')
    n_ok = 0
    for score, probs, th in sorted(found, key=lambda z: z[0]):
        print(' (a, b, g, d) =', tuple(str(p) for p in probs))
        n_ok += report(th, probs)
    best = min(found, key=lambda z: z[0])
    print(f'{n_ok} of {len(found)} solutions have all roles; the smallest sum of absolute values,', best[0],
          ', is attained with (a, b, g, d) =', tuple(str(p) for p in best[1]),
          'by Example 1:', bool(np.array_equal(best[2], EXAMPLE1)))
