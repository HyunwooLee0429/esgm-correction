"""Experiments of Section EC.3 (Table EC.2 and the facility location paragraph); full Gurobi license needed.

    python run_revision.py --stages env          # versions, CPU and license check only
    python run_revision.py --quick               # smoke test, small sizes, writes ../results_quick/E/ (a few minutes)
    python run_revision.py                       # everything, writes ../results/E/
    python run_revision.py --workers 8 --only ls # one experiment family (ls or cfld)
    python run_revision.py --out DIR             # another output folder

Jobs run in parallel (one Gurobi thread each).  Each finished job is appended at once to its CSV file, and jobs
already in the CSV are skipped, so the run can be stopped and restarted.  Keep the computer from sleeping.

Experiments
  ls    lot-sizing game of CM (EC.5), two players, exact pricing; T in {10, 20, 50}, 10 instances each, both
        readings of who sets the price ("active", "setup"); 1,800 s per game.
  cfld  facility location and design game of CM (Section 3.2), two players, synthetic instances with L = 50,
        beta = 0.5, dmax = 20 (CM's base case); budgets (10,10), (10,20), (20,20), (20,40), (40,40), 3 instances
        each; local relaxation (bucket fallback for customers with more than 2,000 local configurations);
        bucketed relaxation (K = 16) on budgets (10,10) and (20,20) for comparison; 14,400 s per game.
Every equilibrium returned is certified against the full game by an exact best response."""
from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np


# ---------------------------------------------------------------- one job

def run_ls(T, seed, market, tlim):
    from core import corrected_esgm
    from lotsizing import LotSizingGame
    g = LotSizingGame.random(T, seed, market)
    res = corrected_esgm(g, time_limit=tlim, seed=seed)
    S = res["S"]
    ok, n_mixed = True, 0
    if res["status"] == "done":
        A, B = g.payoff_matrices(S[0], S[1])
        for x, y in res["eqs"]:
            n_mixed += int((x > 1e-9).sum() > 1 or (y > 1e-9).sum() > 1)
            b0 = g.best_response(0, g.marginals(S[1], y)); b1 = g.best_response(1, g.marginals(S[0], x))
            ok &= bool(g.payoff_matrices([b0], S[1])[0][0] @ y <= x @ A @ y + 1e-7)
            ok &= bool(x @ g.payoff_matrices(S[0], [b1])[1][:, 0] <= x @ B @ y + 1e-7)
    return dict(T=T, seed=seed, market=market, status=res["status"], S0=len(S[0]), S1=len(S[1]),
                init0=res["n_init"][0], init1=res["n_init"][1], calls0=res["calls"][0], calls1=res["calls"][1],
                n_eq=len(res["eqs"]), n_mixed=n_mixed, certified=ok if res["status"] == "done" else "",
                t_pricing=round(res["t_pricing"], 2), time=round(res["time"], 2))


class _Configured:
    def __init__(self, g, mode, K, max_configs):
        self.g, self.mode, self.K, self.max_configs = g, mode, K, max_configs
        self.n_local = []

    def __getattr__(self, name):
        return getattr(self.g, name)

    def pricer(self, p):
        pr = self.g.pricer(p, self.K, self.mode, self.max_configs)
        self.n_local.append(pr.n_local)
        return pr


def run_cfld(L, budgets, seed, mode, K, max_configs, beta, dmax, tlim):
    from cfld import CFLDGame
    from core import corrected_esgm
    g = CFLDGame.random(L, seed, list(budgets), beta, dmax)
    cg = _Configured(g, mode, K, max_configs)
    res = corrected_esgm(cg, time_limit=tlim, seed=seed)
    S = res["S"]
    ok, n_mixed = True, 0
    if res["status"] == "done":
        A, B = g.payoff_matrices(S[0], S[1])
        for x, y in res["eqs"]:
            n_mixed += int((x > 1e-9).sum() > 1 or (y > 1e-9).sum() > 1)
            iy, ix = np.where(y > 1e-9)[0], np.where(x > 1e-9)[0]
            b0 = g.best_response(0, [S[1][j] for j in iy], y[iy])
            b1 = g.best_response(1, [S[0][i] for i in ix], x[ix])
            ok &= bool(sum(y[j] * g.payoff(0, b0, S[1][j]) for j in iy) <= x @ A @ y + 1e-7)
            ok &= bool(sum(x[i] * g.payoff(1, b1, S[0][i]) for i in ix) <= x @ B @ y + 1e-7)
    return dict(L=L, budgets=f"{budgets[0]}/{budgets[1]}", seed=seed, mode=mode, K=K, max_configs=max_configs,
                beta=beta, dmax=dmax, local_customers="/".join(map(str, cg.n_local)), status=res["status"],
                S0=len(S[0]), S1=len(S[1]), init0=res["n_init"][0], init1=res["n_init"][1],
                calls0=res["calls"][0], calls1=res["calls"][1], n_eq=len(res["eqs"]), n_mixed=n_mixed,
                certified=ok if res["status"] == "done" else "",
                t_pricing=round(res["t_pricing"], 2), time=round(res["time"], 2))


def run_job(job):
    kind, kw = job
    t0 = time.time()
    try:
        row = run_ls(**kw) if kind == "ls" else run_cfld(**kw)
    except Exception as e:                                       # record and continue with the other jobs
        row = dict(kw, status=f"error: {type(e).__name__}: {e}"[:300], time=round(time.time() - t0, 2))
    return kind, kw, row


# ---------------------------------------------------------------- job lists

def jobs(quick):
    out = []
    if quick:
        for market in ("active", "setup"):
            for T in (6, 10):
                for seed in range(2):
                    out.append(("ls", dict(T=T, seed=seed, market=market, tlim=120.0)))
        for budgets in ((14, 14),):
            for seed in range(2):
                out.append(("cfld", dict(L=8, budgets=budgets, seed=seed, mode="local", K=16, max_configs=5000,
                                         beta=0.5, dmax=20.0, tlim=300.0)))
                out.append(("cfld", dict(L=8, budgets=budgets, seed=seed, mode="bucket", K=16, max_configs=0,
                                         beta=0.5, dmax=20.0, tlim=300.0)))
        return out
    # long jobs first, for a shorter total run time
    for budgets in ((40, 40), (20, 40), (20, 20), (10, 20), (10, 10)):
        for seed in range(3):
            out.append(("cfld", dict(L=50, budgets=budgets, seed=seed, mode="local", K=16, max_configs=2000,
                                     beta=0.5, dmax=20.0, tlim=14400.0)))
    for budgets in ((20, 20), (10, 10)):
        for seed in range(3):
            out.append(("cfld", dict(L=50, budgets=budgets, seed=seed, mode="bucket", K=16, max_configs=0,
                                     beta=0.5, dmax=20.0, tlim=14400.0)))
    for T in (50, 20, 10):
        for market in ("active", "setup"):
            for seed in range(10):
                out.append(("ls", dict(T=T, seed=seed, market=market, tlim=1800.0)))
    return out


def csv_name(kind, kw):
    if kind == "ls":
        return f"ls_{kw['market']}.csv"
    return f"cfld_{kw['mode']}.csv"


def job_key(kind, kw):
    if kind == "ls":
        return (str(kw["T"]), str(kw["seed"]), kw["market"])
    return (str(kw["L"]), f"{kw['budgets'][0]}/{kw['budgets'][1]}", str(kw["seed"]), kw["mode"])


def row_key(kind, row):
    if kind == "ls":
        return (str(row["T"]), str(row["seed"]), row["market"])
    b = row["budgets"] if isinstance(row["budgets"], str) else f"{row['budgets'][0]}/{row['budgets'][1]}"
    return (str(row["L"]), b, str(row["seed"]), row["mode"])


def done_keys(path, kind):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as fh:
        return {row_key(kind, r) for r in csv.DictReader(fh) if not r["status"].startswith("error")}


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)


# ---------------------------------------------------------------- environment

def total_ram_gb():
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS(); ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return ms.ullTotalPhys / 2 ** 30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except Exception:
        return None


def env_check(allow_limited):
    import gurobipy as gp
    import scipy
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"Gurobi {'.'.join(map(str, gp.gurobi.version()))}")
    ram = total_ram_gb()
    print(f"{platform.platform()}, {platform.processor()}, {os.cpu_count()} logical CPUs, "
          + (f"RAM {ram:.0f} GB" if ram else "RAM unknown"))
    m = gp.Model(); m.Params.OutputFlag = 0
    x = m.addVars(3000, ub=1.0)
    m.setObjective(gp.quicksum(x.values()), gp.GRB.MAXIMIZE)
    try:
        m.optimize()
        print("Gurobi license: full (3,000-variable test model solved)")
    except gp.GurobiError as e:
        print(f"Gurobi license: size-limited ({e})")
        if not allow_limited:
            sys.exit("Stopping: the full runs need an unrestricted license (use --allow-limited to force).")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="all", help="env | all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["ls", "cfld"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-limited", action="store_true")
    ap.add_argument("--out", help="output folder (default ../results/E, or ../results_quick/E with --quick)")
    a = ap.parse_args()
    if a.out:
        a.out = os.path.abspath(a.out)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    env_check(a.allow_limited or a.quick)
    if a.stages == "env":
        return
    outdir = a.out or os.path.join("..", "results_quick" if a.quick else "results", "E")
    os.makedirs(outdir, exist_ok=True)
    ram = total_ram_gb()
    if ram and "ESGM_MEMLIMIT_GB" not in os.environ:          # each worker gets an equal share of 75% of the RAM
        os.environ["ESGM_MEMLIMIT_GB"] = f"{0.75 * ram / a.workers:.1f}"
    print(f"Gurobi memory limit per worker: {os.environ.get('ESGM_MEMLIMIT_GB', 'none')} GB", flush=True)
    todo = []
    for kind, kw in jobs(a.quick):
        if a.only and kind != a.only:
            continue
        if job_key(kind, kw) in done_keys(os.path.join(outdir, csv_name(kind, kw)), kind):
            continue
        todo.append((kind, kw))
    print(f"{len(todo)} jobs to run with {a.workers} workers, results in {outdir}/", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_job, j) for j in todo]
        for k, f in enumerate(as_completed(futs), 1):
            kind, kw, row = f.result()
            append_row(os.path.join(outdir, csv_name(kind, kw)), row)
            short = {c: row[c] for c in row if c in ("T", "L", "budgets", "seed", "market", "mode", "status",
                                                      "S0", "S1", "n_eq", "certified", "time")}
            print(f"[{k}/{len(todo)}, {time.time() - t0:.0f}s] {kind} {short}", flush=True)


if __name__ == "__main__":
    main()
