"""Summarize pilot jsonl files: per |I|, games, games with >=2 supports, misses, times, sample sizes."""
import json, sys, statistics as st
last = {}
for f in sys.argv[1:]:
    for r in map(json.loads, open(f)):
        last[(r["I"], r["m"])] = r          # the last row of each (I, m) counts
rows = list(last.values())
for r in sorted(rows, key=lambda r: (r["I"], r["m"])):
    c, L, R = r["corrected"], r["esgm_literal"], r["esgm_relaxed"]
    print(f'{r["I"]:3d} {r["m"]} corr {c["status"][:12]:12s} S={c["size"]} sup={c["n_supports"]:4d} t={c["time"]:7.2f} cert={c["certified"]} reg={c["max_regret"]:.0e} | '
          f'lit S={L["size"]} sup={L["n_supports"]} miss={L.get("missed")} t={L["time"]} | rel sup={R["n_supports"]} miss={R.get("missed")} t={R["time"]}')
print()
print("I  n  done  >=2sup  lit_miss_games  rel_miss_games  corr_t_med corr_t_max esgm_t_max  |S|corr_avg |S|esgm_avg allcert")
for I in sorted({r["I"] for r in rows}):
    R_ = [r for r in rows if r["I"] == I]
    D = [r for r in R_ if r["corrected"]["status"] == "done"]
    multi = sum(r["corrected"]["n_supports"] >= 2 for r in D)
    lm = sum((r["esgm_literal"].get("missed") or 0) > 0 for r in D)
    rm = sum((r["esgm_relaxed"].get("missed") or 0) > 0 for r in D)
    ct = [r["corrected"]["time"] for r in D]; et = [max(r["esgm_literal"]["time"], r["esgm_relaxed"]["time"]) for r in R_]
    sc = st.mean(sum(r["corrected"]["size"]) for r in D) if D else float("nan")
    se = st.mean(sum(r["esgm_literal"]["size"]) for r in R_)
    cert = all(r[k]["certified"] for r in R_ for k in ("corrected", "esgm_literal", "esgm_relaxed"))
    print(f'{I:2d} {len(R_)} {len(D):4d} {multi:6d} {lm:10d} {rm:15d} {st.median(ct) if ct else 0:12.2f} {max(ct) if ct else 0:9.2f} {max(et):9.2f} {sc:11.1f} {se:9.1f} {cert}')
