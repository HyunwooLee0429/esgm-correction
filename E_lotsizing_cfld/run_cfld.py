"""Corrected eSGM with a sound outer relaxation of the pricing problem on synthetic CFLD instances (two players).

Usage: python run_cfld.py L n_instances budgetA,budgetB mode [K] [beta] [dmax] [time_limit]
    mode = local | bucket   (K = number of buckets for mode bucket)
Every returned equilibrium is checked against the full game with the exact MILP best response."""
import csv
import sys

import numpy as np

from cfld import CFLDGame
from core import corrected_esgm

L = int(sys.argv[1]); n_inst = int(sys.argv[2])
budgets = [int(b) for b in sys.argv[3].split(",")]
mode = sys.argv[4]
K = int(sys.argv[5]) if len(sys.argv) > 5 else 8
beta = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
dmax = float(sys.argv[7]) if len(sys.argv) > 7 else 20.0
tlim = float(sys.argv[8]) if len(sys.argv) > 8 else 3600.0


class Configured:
    def __init__(self, g):
        self.g = g

    def __getattr__(self, name):
        return getattr(self.g, name)

    def pricer(self, p):
        return self.g.pricer(p, K, mode)


rows = []
for seed in range(n_inst):
    g = CFLDGame.random(L, seed, budgets, beta, dmax)
    res = corrected_esgm(Configured(g), time_limit=tlim, seed=seed)
    S = res["S"]
    ok_all, n_mixed = True, 0
    if res["status"] == "done":
        A, B = g.payoff_matrices(S[0], S[1])
        for x, y in res["eqs"]:
            n_mixed += int((x > 1e-9).sum() > 1 or (y > 1e-9).sum() > 1)
            iy, ix = np.where(y > 1e-9)[0], np.where(x > 1e-9)[0]
            b0 = g.best_response(0, [S[1][j] for j in iy], y[iy])
            b1 = g.best_response(1, [S[0][i] for i in ix], x[ix])
            ok_all &= sum(y[j] * g.payoff(0, b0, S[1][j]) for j in iy) <= x @ A @ y + 1e-7
            ok_all &= sum(x[i] * g.payoff(1, b1, S[0][i]) for i in ix) <= x @ B @ y + 1e-7
    row = dict(L=L, seed=seed, budgets=f"{budgets[0]}/{budgets[1]}", mode=mode, K=K if mode == "bucket" else "",
               beta=beta, dmax=dmax, status=res["status"], S0=len(S[0]), S1=len(S[1]),
               init0=res["n_init"][0], init1=res["n_init"][1], calls0=res["calls"][0], calls1=res["calls"][1],
               n_eq=len(res["eqs"]), n_mixed=n_mixed, certified=bool(ok_all),
               t_pricing=round(res["t_pricing"], 2), time=round(res["time"], 2))
    rows.append(row)
    print(row, flush=True)

with open(f"results_cfld_L{L}_{budgets[0]}_{budgets[1]}_{mode}{K if mode == 'bucket' else ''}.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader(); wr.writerows(rows)
