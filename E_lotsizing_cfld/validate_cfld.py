"""Brute-force check of the CFLD relaxation on small instances (all strategies enumerated).

For each instance and each number of buckets K:
  * U^p by one LP per strategy on the full payoff matrix;
  * corrected eSGM with the bucketed relaxation; the final sample must contain U^p (soundness), and the
    excess |S^p| - |U^p| measures how conservative the relaxation is;
  * equilibrium supports of the sampled game vs those of the full game.
Also checks the MILP best response against enumeration."""
import sys
import time

import numpy as np

from core import corrected_esgm, all_equilibria, undominated, supports
from cfld import CFLDGame

L = int(sys.argv[1]) if len(sys.argv) > 1 else 8
n_inst = int(sys.argv[2]) if len(sys.argv) > 2 else 3
Ks = [int(k) for k in sys.argv[3].split(",")] if len(sys.argv) > 3 else [4, 8, 16]
budgets = [int(b) for b in sys.argv[4].split(",")] if len(sys.argv) > 4 else [14, 14]


class WithK:
    """Wraps a game so that corrected_esgm uses a pricer with K buckets."""
    def __init__(self, g, K):
        self.g, self.K = g, K

    def __getattr__(self, name):
        return getattr(self.g, name)

    def pricer(self, p):
        return self.g.pricer(p, self.K) if self.K > 0 else self.g.pricer(p, mode="local", max_configs=10**9)


for seed in range(n_inst):
    g = CFLDGame.random(L, seed, budgets)
    X = [g.enumerate_strategies(p) for p in range(2)]
    A, B = g.payoff_matrices(X[0], X[1])
    rng = np.random.default_rng(seed)
    for _ in range(5):                                      # MILP best response vs enumeration
        k = int(rng.integers(1, 4))
        idx = rng.integers(len(X[1]), size=k); wts = rng.dirichlet(np.ones(k))
        br = g.best_response(0, [X[1][i] for i in idx], wts)
        val = sum(wt * A[:, i] for wt, i in zip(wts, idx))
        brv = sum(wt * g.payoff(0, br, X[1][i]) for wt, i in zip(wts, idx))
        assert brv >= val.max() - 1e-7, (brv, val.max())
    U = [set(undominated(A)), set(undominated(B.T))]
    keyidx = [{g.key(s): k for k, s in enumerate(X[p])} for p in range(2)]
    full_eqs, _ = all_equilibria(A, B)
    sup_full = supports(full_eqs, X[0], X[1], g)
    print(f"L={L} seed={seed} budgets={budgets}: |X|={len(X[0])},{len(X[1])}  |U|={len(U[0])},{len(U[1])}  "
          f"#NE supports={len(sup_full)}")
    for K in Ks:
        t0 = time.perf_counter()
        res = corrected_esgm(WithK(g, K), time_limit=1800, seed=seed)
        S = [set(keyidx[p][g.key(s)] for s in res["S"][p]) for p in range(2)]
        sup_S = supports(res["eqs"], res["S"][0], res["S"][1], g)
        print(f"   {'local' if K == 0 else f'K={K:2d}'}: status={res['status']}  |S|={len(S[0])},{len(S[1])} (init {res['n_init']})  "
              f"U subset S: {U[0] <= S[0] and U[1] <= S[1]}  supports equal: {sup_full == sup_S}  "
              f"calls={res['calls']}  time={time.perf_counter() - t0:.1f}s")
