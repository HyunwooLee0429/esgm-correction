"""Two helpers used by esgm.py: the Result container and polymatrix_payoffs (payoff matrices of a sampled game)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .game import MixedProfile


@dataclass
class Result:
    status: str                 # 'NE', 'time_limit', 'stalled' (no new strategy although regret > tol)
    profile: MixedProfile | None
    regret: float
    time: float
    iters: int
    stats: dict = field(default_factory=dict)


def polymatrix_payoffs(game, S):
    """Payoff blocks of the restricted game.  P[p][k][s,t] = payoff to p
    playing S[p][s] against S[k][t] (k != p); a[p][s] = own linear term."""
    n = game.n
    X = [np.array(S[p]) for p in range(n)]          # (|S_p|, m_p)
    a = [X[p] @ game.c[p] + np.array([game.own(p, s) for s in X[p]]) for p in range(n)]
    P = [[None] * n for _ in range(n)]
    for p in range(n):
        for k in range(n):
            if k != p:
                P[p][k] = X[p] @ game.Q[p][k].T @ X[k].T   # s,t -> x_t^T Q x_s
    return a, P
