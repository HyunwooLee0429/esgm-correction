"""Corrected eSGM with the exact pricing problem on CM's lot-sizing instances (two players).

Usage: python run_lotsizing.py T1,T2,... n_instances [market] [time_limit]
Every returned equilibrium is checked against the full game: no plan of either player does better than the
equilibrium payoff against the competitor's mixed strategy (best response by dynamic programming)."""
import csv
import sys
import time

import numpy as np

from core import corrected_esgm
from lotsizing import LotSizingGame

Ts = [int(t) for t in sys.argv[1].split(",")]
n_inst = int(sys.argv[2])
market = sys.argv[3] if len(sys.argv) > 3 else "active"
tlim = float(sys.argv[4]) if len(sys.argv) > 4 else 1800.0

rows = []
for T in Ts:
    for seed in range(n_inst):
        g = LotSizingGame.random(T, seed, market)
        res = corrected_esgm(g, time_limit=tlim, seed=seed)
        S = res["S"]
        ok_all, n_mixed = True, 0
        if res["status"] == "done":
            A, B = g.payoff_matrices(S[0], S[1])
            for x, y in res["eqs"]:
                n_mixed += int((x > 1e-9).sum() > 1 or (y > 1e-9).sum() > 1)
                v0, v1 = x @ A @ y, x @ B @ y
                b0 = g.best_response(0, g.marginals(S[1], y)); b1 = g.best_response(1, g.marginals(S[0], x))
                ok_all &= g.payoff_matrices([b0], S[1])[0][0] @ y <= v0 + 1e-7
                ok_all &= x @ g.payoff_matrices(S[0], [b1])[1][:, 0] <= v1 + 1e-7
        row = dict(T=T, seed=seed, market=market, status=res["status"], S0=len(S[0]), S1=len(S[1]),
                   init0=res["n_init"][0], init1=res["n_init"][1], calls0=res["calls"][0], calls1=res["calls"][1],
                   n_eq=len(res["eqs"]), n_mixed=n_mixed, certified=ok_all,
                   t_pricing=round(res["t_pricing"], 2), time=round(res["time"], 2))
        rows.append(row)
        print(row, flush=True)

with open(f"results_lotsizing_{market}_{'_'.join(map(str, Ts))}.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader(); wr.writerows(rows)
