"""Numbers of Section EC.3 from the CSV files written by run_ec3.py.

    python summarize.py DIR        # DIR holds ls_active.csv, ls_setup.csv, cfld_local.csv, cfld_bucket.csv

Prints the LaTeX rows of Table EC.2 (lot sizing), the numbers in its footnote, and the counts quoted in the
paragraph on facility location games.  Missing files are skipped."""
import csv
import os
import statistics
import sys


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as fh:
        return [r for r in csv.DictReader(fh) if not r["status"].startswith("error")]


def fmt_time(v):
    return f"{v:.1f}" if v < 100 else f"{v:.0f}"


def lot_sizing(d):
    rows = {m: read(os.path.join(d, f"ls_{m}.csv")) for m in ("setup", "active")}
    label = {"setup": "Setup in period $t$", "active": "Setup at or before $t$"}
    print("Table EC.2 (lot sizing), LaTeX rows")
    for m in ("setup", "active"):
        if rows[m] is None:
            print(f"  ls_{m}.csv not found"); continue
        for k, T in enumerate(sorted({int(r["T"]) for r in rows[m]})):
            g = [r for r in rows[m] if int(r["T"]) == T]
            s = [r for r in g if r["status"] == "done"]
            first = label[m] if k == 0 else ""
            if not s:
                print(f"  {first} & {T} & 0 & -- & -- & -- & TL\\\\"); continue
            neq = [int(r["n_eq"]) for r in s]
            mix = [int(r["n_mixed"]) for r in s]
            size = [int(r["S0"]) + int(r["S1"]) for r in s]
            t = [float(r["time"]) for r in s]
            print(f"  {first} & {T} & {len(s)} & {statistics.mean(neq):.1f} ({max(neq)}) & {statistics.mean(mix):.1f} & "
                  f"{statistics.mean(size):.1f} & {fmt_time(statistics.median(t))} ({fmt_time(max(t))})\\\\"
                  + ("" if len(s) == len(g) else f"   [{len(g) - len(s)} of {len(g)} games at the time limit]"))
    tl = [r for m in rows if rows[m] for r in rows[m] if r["status"] == "time_limit"]
    if tl:
        p1 = [r for r in tl if int(r["calls1"]) == 0]           # players are priced in turn; player 2 never priced
        print(f"Footnote: in {len(p1)} of the {len(tl)} runs at the time limit, the time limit was reached while pricing "
              f"player 1, before pricing began for player 2 ({min(int(r['S0']) for r in p1)} to "
              f"{max(int(r['S0']) for r in p1)} sampled schedules of player 1)")
        print(f"  certified: {all(r['certified'] == 'True' for m in rows if rows[m] for r in rows[m] if r['status'] == 'done')}")


def cfld(d):
    for mode in ("local", "bucket"):
        rows = read(os.path.join(d, f"cfld_{mode}.csv"))
        if rows is None:
            print(f"cfld_{mode}.csv not found"); continue
        print(f"Facility location, {mode} relaxation (L = {sorted({r['L'] for r in rows})})")
        print("  budgets  seed  status      pricing done  |S^1| |S^2|  equilibria (mixed)  certified  pricing (s)  total (s)")
        for r in sorted(rows, key=lambda r: (tuple(map(int, r["budgets"].split("/"))), int(r["seed"]))):
            # pricing finished for both players iff player 2 was priced and the run did not stop in her pricing
            priced = r["status"] == "done" or (float(r["t_pricing"]) < float(r["time"]) - 1)
            print(f"  {r['budgets']:>7}  {r['seed']:>4}  {r['status']:<10}  {str(priced):<12}  {r['S0']:>5} {r['S1']:>5}  "
                  f"{r['n_eq']:>10} ({r['n_mixed'] if r['status'] == 'done' else '-'}){r['certified'] or '-':>9}  {float(r['t_pricing']):>11.0f}  "
                  f"{float(r['time']):>9.0f}")


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_lab", "E")
    lot_sizing(d)
    print()
    cfld(d)
