"""LaTeX rows for the table of the note (games of the size studied by CM), from pilot.jsonl.
Statistics are over the games solved by the corrected eSGM (status 'done'); the last row of each (I, m) counts.
Usage: python make_table.py pilot.jsonl"""
import json, sys, statistics as st
last = {}
for r in map(json.loads, open(sys.argv[1])):
    last[(r["I"], r["m"])] = r
rows = list(last.values())
assert all(r[k]["certified"] for r in rows for k in ("corrected", "esgm_literal", "esgm_relaxed"))
print("% |I| & solved & >=2 NE & games with a miss (literal/relaxed) & missed/total supports & |S| eSGM & |S| corrected & time eSGM med (max) & time corrected med (max)")
unsolved = []
for I in sorted({r["I"] for r in rows}):
    R = [r for r in rows if r["I"] == I]
    D = [r for r in R if r["corrected"]["status"] == "done"]
    unsolved += [(I, r["m"], r["corrected"]["status"][:12]) for r in R if r["corrected"]["status"] != "done"]
    multi = sum(r["corrected"]["n_supports"] >= 2 for r in D)
    lit = sum(r["esgm_literal"]["missed"] > 0 for r in D); rel = sum(r["esgm_relaxed"]["missed"] > 0 for r in D)
    miss = sum(r["esgm_literal"]["missed"] for r in D); tot = sum(r["corrected"]["n_supports"] for r in D)
    se = st.mean(sum(r["esgm_literal"]["size"]) for r in D); sc = st.mean(sum(r["corrected"]["size"]) for r in D)
    te = [r["esgm_literal"]["time"] for r in D]; tc = [r["corrected"]["time"] for r in D]
    f = lambda v: f"{v:.1f}" if v < 100 else f"{v:.0f}"
    print(f"{I} & {len(D)} & {multi} & {lit}/{rel} & {miss}/{tot} & {se:.1f} & {sc:.1f} & {f(st.median(te))} ({f(max(te))}) & {f(st.median(tc))} ({f(max(tc))})\\\\")
print("% not solved by the corrected eSGM:", unsolved)
