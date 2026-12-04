"""For the games in which the eSGM misses equilibria: sizes of the missed supports (pure or mixed)."""
import json
from games import cm_knapsack
from methods import esgm, corrected
from check import supports, key
for I, m in ((20, 4), (25, 5), (30, 2)):
    g = cm_knapsack(2, I, m, seed=1000 * I + m)
    c = corrected(g, time_limit=1800)
    out = {}
    for reading in ("all_new", "profile_new"):
        e = esgm(g, reading=reading, time_limit=1800)
        Sk = [{key(s) for s in e["S"][p]} for p in range(2)]
        miss = [sup for sup in set(supports(c)) if not all(sup[p] <= Sk[p] for p in range(2))]
        found = set(supports(e))
        out[reading] = dict(n_found=len(found), n_missed=len(miss),
                            missed_sizes=sorted((len(a), len(b)) for a, b in miss),
                            found_sizes=sorted((len(a), len(b)) for a, b in found))
    print(json.dumps(dict(I=I, m=m, n_corrected=len(set(supports(c))), **out)), flush=True)
