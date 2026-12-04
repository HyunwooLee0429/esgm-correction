"""Knapsack games of Croenert and Minner (2024, Oper. Res. 72(2):816-831), Section 3.1, as
ipgsolve.Game objects.  Payoff of player p:
    v^p . x^p + sum_{q != p} sum_i c^{pq}_i x^p_i x^q_i,   x^p binary,  w^p . x^p <= W^p."""
import numpy as np
from ipgsolve.game import Game


def knapsack_game(v, c, w, W, name="knapsack"):
    """v[p], w[p]: length-|I| vectors; c[p][q]: interaction vector of p with q; W[p]: budget."""
    n, I = len(v), len(v[0])
    Q = [[np.diag(np.asarray(c[p][q], float)) if q != p else np.zeros((I, I)) for q in range(n)] for p in range(n)]
    return Game([np.asarray(v[p], float) for p in range(n)], Q,
                [np.asarray(w[p], float)[None, :] for p in range(n)], [np.array([float(W[p])]) for p in range(n)],
                [np.zeros(I)] * n, [np.ones(I)] * n, [np.ones(I, bool)] * n, name=name)


def cm_knapsack(n, I, m, seed):
    """CM's instance generator (their (48)-(51)): v, c ~ U{-100..100}, w ~ U{0..100},
    W^p = floor(m/11 * sum_i w^p_i) with instance number m."""
    rng = np.random.default_rng(seed)
    v = [rng.integers(-100, 101, size=I) for _ in range(n)]
    c = [[rng.integers(-100, 101, size=I) for _ in range(n)] for _ in range(n)]
    w = [rng.integers(0, 101, size=I) for _ in range(n)]
    W = [float((m * int(w[p].sum())) // 11) for p in range(n)]          # exact integer floor
    return knapsack_game(v, c, w, W, name=f"CM_n{n}_I{I}_m{m}_s{seed}")


def unit_game(v1, c12, v2, c21, name="unit"):
    """Two players, unit weights and budget 1: each player invests in at most one technology."""
    I = len(v1)
    return knapsack_game([v1, v2], [[None, c12], [c21, None]], [np.ones(I)] * 2, [1, 1], name=name)


EXAMPLE1 = ((-2, 3, 2), (9, -7, 10), (2, 3, 5), (2, 7, -10))   # Example 1 of the note
EXAMPLE2 = ((-5, -3), (6, 5), (3, 2), (-7, 7))                   # Example 2 of the note
