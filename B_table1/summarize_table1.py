"""Summary of Table 1 (LaTeX rows) and of the numbers quoted in Section 5, from the files of table1.py.
Optionally compares every game with an earlier run (e.g. the original lrsnash run in knapsack_final/).
Usage: python summarize_table1.py OUTDIR [--compare OLDDIR]"""
import argparse, json, os
import numpy as np

ROWS = [('cm', 3), ('cm', 4), ('cm', 5), ('unit', 3), ('unit', 4), ('unit', 5), ('unit', 6), ('unit', 7), ('unit', 8)]
KEYS = ['fig1/literal', 'fig1/relaxed', 'concurrent/literal', 'concurrent/relaxed', 'corrected']

ap = argparse.ArgumentParser(); ap.add_argument('outdir'); ap.add_argument('--compare')
a = ap.parse_args()
lines, stats = [], []
for gen, I in ROWS:
    fn = os.path.join(a.outdir, f'tab_{gen}_I{I}.json')
    if not os.path.exists(fn):
        continue
    R = json.load(open(fn)); M = [r for r in R if r['multi']]
    nmiss = lambda k, sub=R: sum(1 for r in sub if r[k]['miss'] > 0)
    s = dict(gen=gen, I=I, games=len(R), avgX=np.mean([sum(r['n']) for r in R]), multi=len(M),
             lit=nmiss('fig1/literal'), rel=nmiss('fig1/relaxed'), conl=nmiss('concurrent/literal'), conr=nmiss('concurrent/relaxed'),
             cor=nmiss('corrected'), lit_pure=sum(1 for r in R if r['fig1/literal']['pmiss'] > 0),
             rel_pure=sum(1 for r in R if r['fig1/relaxed']['pmiss'] > 0),
             szlit=np.mean([r['fig1/literal']['size'] for r in R]), szcor=np.mean([r['corrected']['size'] for r in R]),
             U=np.mean([r['U'] for r in R]) if 'U' in R[0] else float('nan'), used=np.mean([r['used'] for r in R]),
             corr_eq_U=sum(1 for r in R if 'U' in r and abs(r['corrected']['size'] - r['U']) < 1e-9),
             corr_lt_U=sum(1 for r in R if 'U' in r and r['corrected']['size'] < r['U'] - 1e-9),
             unsound=sum(1 for r in R for k in KEYS if not r[k]['sound']),
             conc_readings_differ=sum(1 for r in R if r['concurrent/literal']['miss'] != r['concurrent/relaxed']['miss']),
             cpu=sum(r.get('time', 0) for r in R))
    stats.append(s)
    cls = r'\cm' if gen == 'cm' else 'Single'
    lines.append(f"{cls} & {I} & {s['avgX']:.1f} & {s['multi']} & {s['lit']} & {s['rel']} & {s['conr']} & "
                 f"{s['szlit']:.2f} & {s['szcor']:.2f} & {s['U']:.2f} & {s['used']:.2f}\\\\")
print('% Table 1 rows: Class & |I| & |X| & >=2 NE & Literal & Relaxed & Every it. & eSGM & Corrected & U & Used in NE')
print('\n'.join(lines))
print()
for s in stats:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
if stats:
    f = lambda k: [s[k] / s['multi'] for s in stats if s['multi']]
    print('\nText of Section 5:')
    print(f"  share of games with >=2 NE that have a miss: literal up to {100*max(f('lit')):.0f}%, relaxed up to {100*max(f('rel')):.0f}%, every it. up to {100*max(f('conr')):.0f}%")
    print(f"  games with a miss under the literal reading: {sum(s['lit'] for s in stats)}, of which a pure one is missed in {sum(s['lit_pure'] for s in stats)}; relaxed reading, pure missed: {sum(s['rel_pure'] for s in stats)}")
    print(f"  corrected misses: {sum(s['cor'] for s in stats)}; unsound returned profiles: {sum(s['unsound'] for s in stats)}; every-it. readings differ: {sum(s['conc_readings_differ'] for s in stats)}")
    print(f"  corrected sample equals U in {min(s['corr_eq_U']/s['games'] for s in stats):.0%} to {max(s['corr_eq_U']/s['games'] for s in stats):.0%} of the games of each row; smaller than U in {sum(s['corr_lt_U'] for s in stats)} games")
    rng = lambda k: f"{100*min(s[k] for s in stats):.0f}% to {100*max(s[k] for s in stats):.0f}%"
    print(f"  sample fractions: corrected {rng('szcor')}, U {rng('U')}, literal {rng('szlit')}, used {rng('used')}")
    for g in ('cm', 'unit'):
        r = [s['szcor'] / s['szlit'] for s in stats if s['gen'] == g]
        if r: print(f"  ratio corrected/literal, class {g}: {min(r):.2f} to {max(r):.2f}")
if a.compare:
    bad = 0; tot = 0
    for gen, I in ROWS:
        fn_new = os.path.join(a.outdir, f'tab_{gen}_I{I}.json'); fn_old = os.path.join(a.compare, f'tab_{gen}_I{I}.json')
        if not (os.path.exists(fn_new) and os.path.exists(fn_old)):
            continue
        for r1, r0 in zip(json.load(open(fn_new)), json.load(open(fn_old))):
            tot += 1
            same = list(r1['n']) == list(r0['n']) and all(r1[k] == r0[k] for k in ('neq', 'multi', 'npure')) and abs(r1['used'] - r0['used']) < 1e-12 \
                and all(r1[k]['miss'] == r0[k]['miss'] and r1[k]['pmiss'] == r0[k]['pmiss'] and abs(r1[k]['size'] - r0[k]['size']) < 1e-12
                        and r1[k]['sound'] == r0[k]['sound'] for k in KEYS)
            bad += not same
    print(f'\ncomparison with {a.compare}: {tot} games, {bad} differ')
