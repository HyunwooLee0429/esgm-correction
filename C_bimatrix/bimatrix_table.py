"""Random bimatrix games of Section EC.2 (originally table.py, seed 20261004), run in parallel over games.
k x k games with payoffs uniform on [0, 1] (nondegenerate with probability one), equilibria by support
enumeration in floating point (esgm_variants.all_ne), random singleton initial sample;
400 games for k = 3..6 and 200 games for k = 7, 8.
Usage: python bimatrix_table.py OUTFILE [--workers 16]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
import argparse, json, time
from multiprocessing import Pool
import numpy as np

V = [('fig1', 'literal'), ('fig1', 'relaxed'), ('concurrent', 'literal'), ('concurrent', 'relaxed')]


def instances():
    rng = np.random.default_rng(20261004)
    out = []
    for m in [3, 4, 5, 6, 7, 8]:
        R = 400 if m <= 6 else 200
        for r in range(R):
            A = rng.random((m, m)); B = rng.random((m, m))
            i0, j0 = int(rng.integers(m)), int(rng.integers(m))
            out.append((m, A, B, i0, j0))
    return out


def one_game(args):
    from esgm_variants import esgm, corrected, all_ne, key, is_ne
    m, A, B, i0, j0 = args
    t0 = time.perf_counter()
    F = all_ne(A, B); full = {key(e) for e in F}
    pure = {key(e) for e in F if e[0].max() > 1 - 1e-9 and e[1].max() > 1 - 1e-9}
    row = dict(m=m, miss={}, pmiss={}, size={}, unsound=0)
    for v in V:
        P, T1, T2, _ = esgm(A, B, [i0], [j0], *v); got = {key(e) for e in P}
        row['unsound'] += sum(not is_ne(A, B, x, y) for x, y in P)
        row['miss'][f'{v[0]}/{v[1]}'] = bool(full - got); row['pmiss'][f'{v[0]}/{v[1]}'] = bool(pure - got)
        row['size'][f'{v[0]}/{v[1]}'] = (len(T1) + len(T2)) / (2 * m)
    P, C1, C2, _ = corrected(A, B, [i0], [j0])
    row['cmiss'] = bool(full - {key(e) for e in P}); row['csize'] = (len(C1) + len(C2)) / (2 * m)
    row['unsound'] += sum(not is_ne(A, B, x, y) for x, y in P)
    P, D1, D2, _ = corrected(A, B, [i0], [j0], strong=True); row['cssize'] = (len(D1) + len(D2)) / (2 * m)
    row['used'] = sum(len({i for e in F for i in np.nonzero(e[t] > 1e-9)[0]}) for t in (0, 1)) / (2 * m)
    row['time'] = time.perf_counter() - t0
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('outfile'); ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0, help='first LIMIT games of each size only (for timing)')
    a = ap.parse_args()
    inst = instances()
    if a.limit:
        inst = [g for k in range(3, 9) for g in [x for x in inst if x[0] == k][:a.limit]]
    t = time.time()
    with Pool(a.workers) as pool:
        games = pool.map(one_game, inst, chunksize=1)
    rows = []
    for m in [3, 4, 5, 6, 7, 8]:
        G = [g for g in games if g['m'] == m]
        if not G:
            continue
        R = len(G)
        row = dict(m=m, R=R, miss={f'{a_}/{b}': 100 * sum(g['miss'][f'{a_}/{b}'] for g in G) / R for a_, b in V},
                   pmiss={f'{a_}/{b}': sum(g['pmiss'][f'{a_}/{b}'] for g in G) for a_, b in V},
                   size={f'{a_}/{b}': float(np.mean([g['size'][f'{a_}/{b}'] for g in G])) for a_, b in V},
                   cmiss=100 * sum(g['cmiss'] for g in G) / R, csize=float(np.mean([g['csize'] for g in G])),
                   cssize=float(np.mean([g['cssize'] for g in G])), used=float(np.mean([g['used'] for g in G])),
                   unsound=sum(g['unsound'] for g in G), cpu=sum(g['time'] for g in G))
        rows.append(row); print(json.dumps(row), flush=True)
    json.dump(rows, open(a.outfile, 'w'), indent=1)
    print('wall', round(time.time() - t), 's', flush=True)


if __name__ == '__main__':
    main()
