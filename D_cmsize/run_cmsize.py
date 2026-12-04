"""Table 2 and Table EC.1 of the note: two-player knapsack games from CM's generator, |I| in {10,...,30},
one game per instance number m = 1..9 (seed 1000 |I| + m).  For each game: corrected eSGM, eSGM (literal
and relaxed reading of CM (22)), certification of every returned profile against the full action sets,
and the equilibrium supports of the corrected eSGM that are not contained in the eSGM's final sample.

Games are run in parallel (one Gurobi thread per process); rows are appended to OUT.jsonl as games finish.
Rows already present are skipped, except rows with a Gurobi error, which are run again (the tables use
the last row of each game).
Usage: python run_cmsize.py OUT.jsonl [--workers 8] [--time-limit 1800] [--sizes 10,15,20,25,30]"""
import argparse, json, os, sys, time
from multiprocessing import Pool


def one_game(args):
    I, m, TL = args
    import gurobipy as gp
    from games import cm_knapsack
    from methods import esgm, corrected
    from check import supports, certify_all, missed
    g = cm_knapsack(2, I, m, seed=1000 * I + m)
    row = dict(I=I, m=m, W=[float(g.b[p][0]) for p in range(2)])

    def run(fn, **kw):
        try:
            return fn(g, time_limit=TL, **kw)
        except gp.GurobiError as e:
            return dict(status="gurobi_error: " + str(e)[:60], S=[[], []], eqs=[], rounds=0, time=float("nan"))
    res = dict(corrected=run(corrected), esgm_literal=run(esgm, reading="all_new"), esgm_relaxed=run(esgm, reading="profile_new"))
    for k, r in res.items():
        ok, worst = certify_all(g, r)
        row[k] = dict(status=r["status"], size=[len(s) for s in r["S"]], n_supports=len(set(supports(r))), n_eq=len(r["eqs"]),
                      time=round(r["time"], 2), rounds=r["rounds"], certified=ok, max_regret=worst)
    if res["corrected"]["status"] == "done":
        for k in ("esgm_literal", "esgm_relaxed"):
            row[k]["missed"] = missed(res["corrected"], res[k])
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=1800.0); ap.add_argument("--sizes", default="10,15,20,25,30")
    ap.add_argument("--redo", default="", help="games to run again, e.g. 20:6,30:6 (the new rows are appended)")
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for r in map(json.loads, open(a.out)):
            if not any(r[k]["status"].startswith("gurobi_error") for k in ("corrected", "esgm_literal", "esgm_relaxed")):
                done.add((r["I"], r["m"]))
    for g in filter(None, a.redo.split(",")):
        done.discard(tuple(int(t) for t in g.split(":")))
    sizes = [int(s) for s in a.sizes.split(",")]
    jobs = [(I, m, a.time_limit) for I in sorted(sizes, reverse=True) for m in range(1, 10) if (I, m) not in done]
    print(len(jobs), "games to run,", len(done), "already done", flush=True)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=1) as pool, open(a.out, "a") as f:
        for row in pool.imap_unordered(one_game, jobs):
            f.write(json.dumps(row) + "\n"); f.flush()
            c = row["corrected"]
            print(f'[{time.time() - t0:7.0f}s] I={row["I"]} m={row["m"]} corrected {c["status"][:20]} '
                  f'supports={c["n_supports"]} t={c["time"]} | eSGM supports={row["esgm_literal"]["n_supports"]} '
                  f'missed={row["esgm_literal"].get("missed")}', flush=True)


if __name__ == "__main__":
    main()
