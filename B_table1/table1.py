"""Table 1 of the note: random knapsack games of CM Section 3.1 with enumerated action sets, initialized at x_LB.

Same computation as knapsack_final/table_knap.py and undominated_fraction.py (same generators and seeds,
500 games per row), run in parallel over games:
  gen 'cm'  : v, c ~ U{-100..100}, w ~ U{0..100}, W^p = (m/11) sum_i w^p_i, m ~ U{1..9}   (CM (51)), seed 700 + |I|
  gen 'unit': v, c ~ U{-100..100}, w = 1, W = 1 (at most one technology),                 seed 800 + |I|
Methods: original eSGM (Figure 1 order, literal / relaxed reading; both subproblems in every iteration,
both readings) and corrected eSGM (subproblem I + belief pricing LP, lowest-index priced strategy).
Ground truth: all extreme equilibria in exact arithmetic (lib/exact_ne.py, which replaces lrsnash and
gives the same output).  A method misses an equilibrium iff some extreme equilibrium has a support that
is not contained in its final sample.

Usage: python table1.py OUTDIR [--workers 16] [--rows cm3,cm4,...] [--games 500]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
import argparse, itertools, json, time
from multiprocessing import Pool
import numpy as np

ROWS = [('cm', 3), ('cm', 4), ('cm', 5), ('unit', 3), ('unit', 4), ('unit', 5), ('unit', 6), ('unit', 7), ('unit', 8)]
VARIANTS = [('fig1', 'literal'), ('fig1', 'relaxed'), ('concurrent', 'literal'), ('concurrent', 'relaxed')]


def instances(gen, I, N):
    """The N games of one row, in the order of the original script (one RNG stream per row)."""
    rng = np.random.default_rng((700 if gen == 'cm' else 800) + I)
    out = []
    for _ in range(N):
        v = rng.integers(-100, 101, size=(2, I)); c = rng.integers(-100, 101, size=(2, I))
        if gen == 'cm':
            w = rng.integers(0, 101, size=(2, I)); m = int(rng.integers(1, 10)); W = [m / 11 * w[p].sum() for p in range(2)]
        else:
            w = np.ones((2, I), int); W = [1, 1]
        out.append((gen, I, v, c, w, W))
    return out


def one_game(args):
    from knap import lrs_eq, esgm, supp, exists_eq_with
    from esgm_variants import priced
    gen, I, v, c, w, W = args
    t0 = time.perf_counter()
    strats = lambda w, W: [np.array(s) for s in itertools.product([0, 1], repeat=I) if np.dot(w, s) <= W + 1e-9]

    def corrected(A, B, S1, S2):
        m, n = A.shape; S1 = set(S1); S2 = set(S2)
        while True:
            a1 = {i for i in range(m) if i not in S1 and exists_eq_with(A, B, S1, S2, row=i)}
            a2 = {j for j in range(n) if j not in S2 and exists_eq_with(A, B, S1, S2, col=j)}
            if not (a1 or a2):
                p1 = [i for i in range(m) if i not in S1 and priced(A, S1, i)]
                p2 = [j for j in range(n) if j not in S2 and priced(B.T, S2, j)]
                if p1: a1.add(p1[0])
                if p2: a2.add(p2[0])
            if not (a1 or a2):
                return S1, S2
            S1 |= a1; S2 |= a2

    def sound(A, B, S1, S2):
        s1 = sorted(S1); s2 = sorted(S2)
        for x, y in lrs_eq(A[np.ix_(s1, s2)], B[np.ix_(s1, s2)]):
            xf = np.zeros(A.shape[0]); yf = np.zeros(A.shape[1])
            xf[s1] = [float(t) for t in x]; yf[s2] = [float(t) for t in y]
            if (A @ yf).max() > xf @ A @ yf + 1e-6 or (B.T @ xf).max() > xf @ B @ yf + 1e-6:
                return False
        return True

    X1 = strats(w[0], W[0]); X2 = strats(w[1], W[1])
    A = np.array([[v[0] @ x + c[0] @ (x * y) for y in X2] for x in X1], float)
    B = np.array([[v[1] @ y + c[1] @ (x * y) for y in X2] for x in X1], float)
    i0 = int(np.argmax([v[0] @ x for x in X1])); j0 = int(np.argmax([v[1] @ y for y in X2]))
    E = lrs_eq(A, B)
    used = (len(set().union(*[supp(x) for x, _ in E])) + len(set().union(*[supp(y) for _, y in E]))) / (len(X1) + len(X2))
    row = dict(n=(len(X1), len(X2)), neq=len(E), multi=len(E) > 1, used=used,
               npure=sum(1 for x, y in E if len(supp(x)) == 1 and len(supp(y)) == 1))
    for o, cd in VARIANTS:
        S1, S2, _ = esgm(A, B, {i0}, {j0}, o, cd)
        miss = [e for e in E if not (supp(e[0]) <= S1 and supp(e[1]) <= S2)]
        row[o + '/' + cd] = dict(miss=len(miss), pmiss=sum(1 for x, y in miss if len(supp(x)) == 1 and len(supp(y)) == 1),
                                 size=(len(S1) + len(S2)) / (len(X1) + len(X2)), sound=sound(A, B, S1, S2))
    S1, S2 = corrected(A, B, {i0}, {j0})
    miss = [e for e in E if not (supp(e[0]) <= S1 and supp(e[1]) <= S2)]
    row['corrected'] = dict(miss=len(miss), pmiss=0, size=(len(S1) + len(S2)) / (len(X1) + len(X2)), sound=sound(A, B, S1, S2))
    # strategies that are not strictly dominated (undominated_fraction.py)
    # a strategy is not strictly dominated iff the pricing LP against all other strategies is feasible;
    # a player's only strategy is never dominated (the LP with an empty comparison set is not used)
    u1 = [i for i in range(len(X1)) if len(X1) == 1 or priced(A, [s for s in range(len(X1)) if s != i], i)]
    u2 = [j for j in range(len(X2)) if len(X2) == 1 or priced(B.T, [s for s in range(len(X2)) if s != j], j)]
    row['U'] = (len(u1) + len(u2)) / (len(X1) + len(X2))
    row['time'] = time.perf_counter() - t0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir'); ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--rows', default=','.join(f'{g}{I}' for g, I in ROWS)); ap.add_argument('--games', type=int, default=500)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rows = [r for r in ROWS if f'{r[0]}{r[1]}' in a.rows.split(',')]
    with Pool(a.workers) as pool:
        for gen, I in rows:
            fn = os.path.join(a.outdir, f'tab_{gen}_I{I}.json')
            if os.path.exists(fn):
                print('skip', fn, flush=True); continue
            t = time.time()
            res = pool.map(one_game, instances(gen, I, a.games), chunksize=1)
            json.dump(res, open(fn, 'w'))
            print(gen, I, len(res), 'games', round(time.time() - t), 's wall,', round(sum(r['time'] for r in res)), 's cpu', flush=True)


if __name__ == '__main__':
    main()
