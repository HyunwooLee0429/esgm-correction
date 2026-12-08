"""Run every computation of the note on one machine, with standard tools only (Python, NumPy, SciPy, Gurobi).

Stages (results go to results/<stage>/, wall times to results/timings.json):
  env  check of Python, NumPy, SciPy, gurobipy and of the Gurobi license (must not be size-limited)
  A    Examples 1 and 2, Remark 1, Proposition 2 and the repairs after it (Section 3.3),
       Section 6 (eSGM-PO / eSGM-WM)                                                     A_examples/
  B    Table 1: 9 x 500 random knapsack games with enumerated action sets            B_table1/
  C    Section EC.4: 2,000 random bimatrix games                                     C_bimatrix/
  V    validation of the corrected eSGM, the master problem and the corrected eSGM-WM on 210 small games
       D_cmsize/validate_small.py, D_cmsize/validate_wm.py
  D    Table 2 and Table EC.1: 45 knapsack games of the size studied by CM             D_cmsize/
  E    Section EC.3: lot-sizing and facility location games (Table EC.2): brute-force validation on small
       games, then the batch of run_revision.py (up to about 12 hours); only with --stages E     E_lotsizing_cfld/

Usage (Windows: Anaconda Prompt, then `conda activate research`):
  python run_all.py --quick                      smoke test of stages A to D, a few minutes, into results_quick/
  python run_all.py                              stages A, B, C, V, D
  python run_all.py --stages D                   one stage (env always runs)
  python run_all.py --stages E                   Section EC.3, about 12 hours (python run_all.py --quick --stages E: minutes)
Options: --workers N (stages B, C; default 16), --timed-workers N (stage D, whose run times are reported in
the note; default 8, also used by stage E), --time-limit S (stage D, default 1800)."""
import argparse, json, os, platform, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
REF = os.path.join(HERE, "reference_results_cloud")      # earlier run (cloud machine); results must agree


def sh(args, cwd, log):
    """Run a command, echo its output and save it to `log`; return the wall time."""
    t = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write("    " + line); f.write(line); f.flush()
        p.wait()
    if p.returncode != 0:
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(args)}  (see {log})")
    return time.time() - t


def env_check(out, license_check=True):
    import numpy, scipy
    info = dict(python=sys.version.split()[0], platform=platform.platform(), processor=platform.processor(),
                cpus=os.cpu_count(), numpy=numpy.__version__, scipy=scipy.__version__)
    from scipy.optimize import milp                      # needs SciPy >= 1.9
    import gurobipy as gp
    info["gurobi"] = ".".join(map(str, gp.gurobi.version()))
    if license_check:
        with gp.Env(empty=True) as e:
            e.setParam("OutputFlag", 0); e.start()
            with gp.Model(env=e) as m:                   # 3,000 variables: fails with a size-limited license
                x = m.addVars(3000, vtype=gp.GRB.BINARY)
                m.addConstr(gp.quicksum(x.values()) <= 1500); m.setObjective(gp.quicksum(x.values()), gp.GRB.MAXIMIZE)
                try:
                    m.optimize()
                except gp.GurobiError as err:
                    raise SystemExit(f"Gurobi license check failed: {err}\nA size-limited (pip) license cannot run stage D; "
                                     "use the full license (check GRB_LICENSE_FILE / gurobi.lic).")
        info["gurobi_license"] = "full (3,000-variable test model solved)"
    print("  ", json.dumps(info))
    json.dump(info, open(os.path.join(out, "environment.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="A,B,C,V,D"); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timed-workers", type=int, default=8); ap.add_argument("--time-limit", type=float, default=1800)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-license-check", action="store_true", help=argparse.SUPPRESS)   # development only
    a = ap.parse_args()
    out = os.path.join(HERE, "results_quick" if a.quick else "results"); os.makedirs(out, exist_ok=True)
    tfile = os.path.join(out, "timings.json")
    timings = json.load(open(tfile)) if os.path.exists(tfile) else {}
    stages = [s.strip() for s in a.stages.split(",")]
    print("== env"); env_check(out, not a.no_license_check)

    if "A" in stages:
        print("== A: examples"); d = os.path.join(out, "A"); os.makedirs(d, exist_ok=True)
        scripts = ["ex1_trace", "ex2_trace", "po_wm", "ex1_repairs"] + ([] if a.quick else ["ex1_margin", "ex1_checks", "ex1_singletons_maxonly", "ex1_construct_lp"])
        t = time.time()
        procs = [(s, subprocess.Popen([PY, s + ".py"], cwd=os.path.join(HERE, "A_examples"), stdout=open(os.path.join(d, s + ".out"), "w"),
                                      stderr=subprocess.STDOUT)) for s in scripts]      # independent, single-threaded
        for s, p in procs:
            p.wait(); print(f"   {s}: exit {p.returncode}, see results/A/{s}.out")
            if p.returncode: raise SystemExit("stage A failed")
            ref = os.path.join(REF, "A", s + ".out")
            if not a.quick and os.path.exists(ref):
                same = open(ref).read() == open(os.path.join(d, s + ".out")).read()
                print(f"   {s}: {'identical to' if same else 'DIFFERENT FROM'} reference_results_cloud/A/{s}.out")
        timings["A"] = time.time() - t

    if "B" in stages:
        print("== B: Table 1"); d = os.path.join(out, "B")
        extra = ["--games", "5", "--rows", "cm3,unit8"] if a.quick else []
        t = sh([PY, "table1.py", d, "--workers", str(a.workers)] + extra, os.path.join(HERE, "B_table1"), os.path.join(out, "B.log"))
        sh([PY, "summarize_table1.py", d] + ([] if a.quick else ["--compare", os.path.join(REF, "B")]),
           os.path.join(HERE, "B_table1"), os.path.join(out, "B_summary.txt"))
        timings["B"] = t

    if "C" in stages:
        print("== C: random bimatrix games"); os.makedirs(os.path.join(out, "C"), exist_ok=True)
        extra = ["--limit", "3"] if a.quick else []
        timings["C"] = sh([PY, "bimatrix_table.py", os.path.join(out, "C", "table_results.json"), "--workers", str(a.workers)] + extra,
                          os.path.join(HERE, "C_bimatrix"), os.path.join(out, "C.log"))
        if not a.quick:
            new = json.load(open(os.path.join(out, "C", "table_results.json")))
            old = json.load(open(os.path.join(REF, "C", "table_results.json")))
            def close(u, v):
                if isinstance(u, dict):
                    return set(u) == set(v) and all(close(u[k], v[k]) for k in u if k != "cpu")
                if isinstance(u, list):
                    return len(u) == len(v) and all(close(x, y) for x, y in zip(u, v))
                return abs(u - v) < 1e-9 if isinstance(u, float) else u == v
            print("   C:", "same as" if close(new, old) else "DIFFERENT FROM", "reference_results_cloud/C")

    if "V" in stages and not a.quick:
        print("== V: validation on small games")
        timings["V"] = sh([PY, "validate_small.py"], os.path.join(HERE, "D_cmsize"), os.path.join(out, "V.log"))
        timings["V_wm"] = sh([PY, "validate_wm.py"], os.path.join(HERE, "D_cmsize"), os.path.join(out, "V_wm.log"))

    if "D" in stages:
        print("== D: games of the size studied by CM"); d = os.path.join(out, "D"); os.makedirs(d, exist_ok=True)
        jl = os.path.join(d, "cmsize.jsonl")
        extra = ["--sizes", "10", "--time-limit", "120"] if a.quick else ["--time-limit", str(a.time_limit)]
        timings["D"] = sh([PY, "run_cmsize.py", jl, "--workers", str(a.timed_workers)] + extra,
                          os.path.join(HERE, "D_cmsize"), os.path.join(out, "D.log"))
        cwd = os.path.join(HERE, "D_cmsize")
        sh([PY, "make_table.py", jl], cwd, os.path.join(d, "table2_rows.tex"))
        sh([PY, "make_ec_table.py", jl], cwd, os.path.join(d, "tableEC1_rows.tex"))
        sh([PY, "summarize.py", jl], cwd, os.path.join(d, "summary.txt"))

    if "E" in stages:
        print("== E: lot-sizing and facility location games"); d = os.path.join(out, "E"); os.makedirs(d, exist_ok=True)
        cwd = os.path.join(HERE, "E_lotsizing_cfld"); t = time.time()
        checks = [] if a.quick else [            # brute force on enumerated games; logs compared without run times
            ("val_ls_T6_active", ["validate_lotsizing.py", "6", "3", "active"]),
            ("val_ls_T8_active", ["validate_lotsizing.py", "8", "5", "active"]),
            ("val_ls_T8_setup", ["validate_lotsizing.py", "8", "5", "setup"]),
            ("val_cfld_L8", ["validate_cfld.py", "8", "4", "4,16,0", "14,14"]),
            ("val_cfld_L10", ["validate_cfld.py", "10", "4", "16,0", "16,16"])]   # needs the full license
        strip = lambda f: re.sub(r"time=[0-9.]+s", "time", open(f).read())
        for name, args in checks:
            log = os.path.join(d, name + ".txt"); sh([PY] + args, cwd, log)
            print(f"   {name}: {'every check passed' if 'False' not in open(log).read() else 'A CHECK FAILED'}")
            ref = os.path.join(REF, "E", name + ".txt")
            if name.startswith("val_ls") and os.path.exists(ref):   # the final sample is U^p, so the log is deterministic
                same = strip(ref) == strip(log)
                print(f"   {name}: {'identical to' if same else 'DIFFERENT FROM'} reference_results_cloud/E/{name}.txt (run times aside)")
        sh([PY, "run_revision.py", "--out", d, "--workers", str(a.timed_workers)] + (["--quick"] if a.quick else []),
           cwd, os.path.join(out, "E.log"))
        sh([PY, "summarize.py", d], cwd, os.path.join(d, "summary.txt"))
        timings["E"] = time.time() - t

    json.dump(timings, open(tfile, "w"), indent=1)
    print("== wall times (s):", {k: round(v) for k, v in timings.items()})


if __name__ == "__main__":
    main()
