"""LaTeX rows of the per-game table in the e-companion (Table EC.1), from pilot.jsonl.  Usage: python make_ec_table.py pilot.jsonl"""
import json, sys
last = {}
for r in map(json.loads, open(sys.argv[1])):
    last[(r["I"], r["m"])] = r
def t(v): return "--" if v != v else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
for (I, m), r in sorted(last.items()):
    c, L, R = r["corrected"], r["esgm_literal"], r["esgm_relaxed"]
    st = c["status"]
    if st == "done":
        cs = f'{sum(c["size"])} & {c["n_supports"]} & {t(c["time"])}'
    elif st == "time_limit":
        cs = f'{sum(c["size"])}$^\\dagger$ & -- & TL'
    else:
        cs = r'\multicolumn{3}{c}{not solved$^\ddagger$}'
    def e(x):
        if x["status"] == "time_limit":
            return f'{sum(x["size"])}$^\\dagger$ & -- & --'
        if x["status"] != "done":
            return r'\multicolumn{3}{c}{not solved$^\ddagger$}'
        return f'{sum(x["size"])} & {x["n_supports"]} & {x.get("missed", "--") if x.get("missed") is not None else "--"}'
    te = max(L["time"], R["time"])
    tl = L["status"] == "time_limit" or R["status"] == "time_limit"
    print(f'{I} & {m} & {cs} & {e(L)} & {e(R)} & {"TL" if tl else t(te)}\\\\')
