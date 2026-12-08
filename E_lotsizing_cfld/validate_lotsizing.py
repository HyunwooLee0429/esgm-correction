"""Brute-force check of the exact lot-sizing pricing on small T (all 2^T plans enumerated).

For each instance:
  * U^p by one LP per plan (core.undominated) on the full payoff matrix;
  * corrected eSGM; with exact pricing every added plan is a best response to a belief, so the final
    sample must equal U^p, not just contain it;
  * equilibrium supports of the sampled game vs those of the full game (same master problem on all plans);
  * DP best response vs enumeration against random beliefs."""
import itertools
import sys
import time

import numpy as np

from core import corrected_esgm, all_equilibria, undominated, supports
from lotsizing import LotSizingGame

T = int(sys.argv[1]) if len(sys.argv) > 1 else 8
n_inst = int(sys.argv[2]) if len(sys.argv) > 2 else 5
market = sys.argv[3] if len(sys.argv) > 3 else "active"

plans = [np.array(v) for v in itertools.product([0, 1], repeat=T)]
for seed in range(n_inst):
    g = LotSizingGame.random(T, seed, market)
    A, B = g.payoff_matrices(plans, plans)
    # spot check of payoff_matrices against payoff()
    rng = np.random.default_rng(seed)
    for _ in range(20):
        i, j = rng.integers(len(plans), size=2)
        assert abs(A[i, j] - g.payoff(0, plans[i], plans[j])) < 1e-9
        assert abs(B[i, j] - g.payoff(1, plans[j], plans[i])) < 1e-9
    # DP best response vs enumeration
    for _ in range(20):
        w = rng.dirichlet(np.ones(len(plans)) * 0.05)
        for p, M in ((0, A), (1, B.T)):
            br = g.best_response(p, g.marginals(plans, w))
            val = M @ w
            assert val[int("".join(map(str, br)), 2)] >= val.max() - 1e-9
    U = [set(undominated(A)), set(undominated(B.T))]
    t0 = time.perf_counter()
    res = corrected_esgm(g, time_limit=600, seed=seed)
    keyidx = {tuple(p): k for k, p in enumerate(plans)}
    S = [set(keyidx[g.key(s)] for s in res["S"][p]) for p in range(2)]
    full_eqs, _ = all_equilibria(A, B)
    sup_full = supports(full_eqs, plans, plans, g)
    sup_S = supports(res["eqs"], res["S"][0], res["S"][1], g)
    print(f"T={T} seed={seed} market={market}: status={res['status']}  |U|={len(U[0])},{len(U[1])}  "
          f"|S|={len(S[0])},{len(S[1])}  S==U: {S[0] == U[0] and S[1] == U[1]}  "
          f"#NE supports full={len(sup_full)} sampled={len(sup_S)} equal={sup_full == sup_S}  "
          f"time={time.perf_counter() - t0:.1f}s")
