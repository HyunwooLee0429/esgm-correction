"""Independent checks: every returned profile is an equilibrium of the full game (best-response MILPs over
the full action sets, ipgsolve.verify.certify), and supports of equilibria."""
import numpy as np
from ipgsolve.game import MixedProfile
from ipgsolve.verify import certify


def key(s):
    return tuple(np.round(s).astype(int))


def supports(res):
    return [tuple(frozenset(key(s) for s, w in zip(res["S"][p], e[p]) if w > 1e-9) for p in range(len(e)))
            for e in res["eqs"]]


def certify_all(game, res, tol=1e-6):
    worst, ok = 0.0, True
    for e in res["eqs"]:
        rep = certify(game, MixedProfile([list(s) for s in res["S"]], [np.asarray(w) for w in e]), tol=tol,
                      enumerate_upto=0)   # always the best-response MILP over the full action set
        ok &= rep["ok"]; worst = max(worst, rep["max_regret"])
    return ok, worst


def missed(ref, other):
    """Supports of equilibria in `ref` (a certified complete run) not contained in the final sample of `other`."""
    Sk = [{key(s) for s in other["S"][p]} for p in range(len(other["S"]))]
    return sum(1 for sup in set(supports(ref)) if not all(sup[p] <= Sk[p] for p in range(len(sup))))
