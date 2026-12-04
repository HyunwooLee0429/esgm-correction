"""Separable (reciprocally-bilinear) integer programming games.

Each player p solves

    max_{x_p}  c_p . x_p + sum_{k != p} x_k^T Q[p][k] x_p
    s.t.       A_p x_p <= b_p,  lb_p <= x_p <= ub_p,  x_{p,j} integer for j in I_p.

Without an own-quadratic term (Qown is None) payoffs are linear in a player's own
strategy, so the expected payoff of a mixed profile depends only on the players' mean
strategies (Carvalho et al., Cut-and-Play, Thm 1).  With Qown (lot-sizing games) that holds
only for the cross terms: opponents still enter through their means, but a player's own
quadratic term must be averaged over its support (expected_payoff).  The oracle and
verify.certify handle Qown.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Game:
    c: list            # c[p]: (m_p,)
    Q: list            # Q[p][k]: (m_k, m_p); Q[p][p] ignored
    A: list            # A[p]: (r_p, m_p)
    b: list            # b[p]: (r_p,)
    lb: list
    ub: list
    integer: list      # integer[p]: bool mask (m_p,)
    name: str = "game"
    meta: dict = field(default_factory=dict)
    Qown: list = None  # Qown[p]: own-quadratic term, payoff includes -1/2 x_p^T Qown[p] x_p (None: absent)

    @property
    def n(self) -> int:
        return len(self.c)

    def dim(self, p: int) -> int:
        return len(self.c[p])

    # ---------------------------------------------------------------- payoffs
    def gradient(self, p: int, xs) -> np.ndarray:
        """Coefficient vector of player p's (linear) payoff given the others'
        (mean) strategies xs[k]."""
        g = np.array(self.c[p], dtype=float)
        for k in range(self.n):
            if k != p:
                g = g + self.Q[p][k].T @ xs[k]
        return g

    def own(self, p: int, x) -> float:
        """Own-quadratic part -1/2 x^T Qown[p] x of player p's payoff (0 for bilinear games)."""
        if self.Qown is None or self.Qown[p] is None:
            return 0.0
        x = np.asarray(x, float)
        return float(-0.5 * x @ self.Qown[p] @ x)

    def has_own(self, p: int) -> bool:
        return self.Qown is not None and self.Qown[p] is not None

    def pure_value(self, p: int, g, x) -> float:
        """Payoff of the pure strategy x for player p when the opponents' means give gradient g."""
        return float(np.asarray(g) @ np.asarray(x, float)) + self.own(p, x)

    def expected_payoff(self, p: int, profile) -> float:
        """Expected payoff of player p under a mixed profile.  Opponents enter only through their means
        (cross terms are bilinear and players randomise independently); the own-quadratic term must be
        averaged over p's own support, not evaluated at its mean."""
        g = self.gradient(p, profile.means())
        return float(sum(w * self.pure_value(p, g, s) for w, s in zip(profile.probs[p], profile.support[p])))

    def payoff(self, p: int, xs) -> float:
        """Payoff at a profile of (pure) strategies xs.  For mixed profiles use expected_payoff: with an
        own-quadratic term, the payoff at the means is not the expected payoff."""
        return self.pure_value(p, self.gradient(p, xs), xs[p])

    def is_feasible(self, p: int, x, tol: float = 1e-7) -> bool:
        x = np.asarray(x, float)
        if np.any(x < self.lb[p] - tol) or np.any(x > self.ub[p] + tol):
            return False
        if self.A[p].size and np.any(self.A[p] @ x > self.b[p] + tol):
            return False
        xi = x[self.integer[p]]
        return bool(np.all(np.abs(xi - np.round(xi)) <= tol))


# ------------------------------------------------------------------ loaders
def load_carvalho(path: str) -> Game:
    """Read an instance in the format of github.com/mxmmargarida/IPG
    (Carvalho, Lodi, Pedroso, EJOR 2022).  Those are the 70 knapsack games
    also used in the Cut-and-Play paper."""
    with open(path, "rb") as f:
        m = int(np.load(f))
        n_I = list(np.load(f))
        n_C = list(np.load(f))
        _n_constr = list(np.load(f))
        c = list(np.load(f, allow_pickle=True))
        Q = list(np.load(f, allow_pickle=True))
        A = list(np.load(f, allow_pickle=True))
        b = list(np.load(f))
    cs, Qs, As, bs, lbs, ubs, ints = [], [], [], [], [], [], []
    for p in range(m):
        d = int(n_I[p]) + int(n_C[p])
        cs.append(np.asarray(c[p], float))
        As.append(np.asarray(A[p], float).reshape(-1, d))
        bs.append(np.asarray(b[p], float).reshape(-1))
        lbs.append(np.zeros(d))
        # binaries for integer part; continuous part unbounded above in the
        # original format (knapsack instances have no continuous vars)
        ub = np.full(d, np.inf)
        ub[: int(n_I[p])] = 1.0
        ubs.append(ub)
        mask = np.zeros(d, bool)
        mask[: int(n_I[p])] = True
        ints.append(mask)
    Qs = [[np.asarray(Q[p][k], float) for k in range(m)] for p in range(m)]
    # In the original code the payoff of p is c_p x_p + sum_k x_k^T Q[p][k] x_p
    # minus 0.5 x_p^T Q[p][p] x_p.  Q[p][p] = 0 for the knapsack game; the lot-sizing game has it.
    Qown = [Qs[p][p] if np.any(Qs[p][p] != 0) else None for p in range(m)]
    for p in range(m):
        Qs[p][p] = np.zeros_like(Qs[p][p])
    name = os.path.splitext(os.path.basename(path))[0]
    return Game(cs, Qs, As, bs, lbs, ubs, ints, name=name,
                Qown=Qown if any(q is not None for q in Qown) else None)


def knapsack_game(n: int, m: int, ins: int, numb_ins: int = 10, seed=None) -> Game:
    """Random knapsack game with the exact generator of Carvalho et al.
    (profits U[-50,50), interactions U[-100,100) on the diagonal, weights
    U[-100,100), capacity = ins/(numb_ins+1) * sum(weights))."""
    rng = np.random.default_rng(seed)
    c = [rng.integers(-50, 50, size=m).astype(float) for _ in range(n)]
    Q = [[np.diag(rng.integers(-100, 100, size=m)).astype(float) for _ in range(n)] for _ in range(n)]
    for p in range(n):
        Q[p][p] = np.zeros((m, m))
    A = [rng.integers(-100, 100, size=(1, m)).astype(float) for _ in range(n)]
    b = [np.array([float(int((ins / (numb_ins + 1)) * A[p].sum()))]) for p in range(n)]
    return Game(c, Q, A, b, [np.zeros(m)] * n, [np.ones(m)] * n,
                [np.ones(m, bool)] * n, name=f"KP_{n}_{m}_{ins}_s{seed}")


# ----------------------------------------------------------- mixed profiles
@dataclass
class MixedProfile:
    support: list      # support[p]: list of pure strategies (np arrays)
    probs: list        # probs[p]: np array of probabilities

    def mean(self, p: int) -> np.ndarray:
        return sum(w * s for w, s in zip(self.probs[p], self.support[p]))

    def means(self):
        return [self.mean(p) for p in range(len(self.support))]

    def support_sizes(self):
        return [int(np.sum(np.asarray(w) > 1e-12)) for w in self.probs]
