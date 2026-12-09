# esgm-correction

Code for the note by H. Lee and R. Hildebrand, "A Note on 'Equilibrium Identification and Selection in Finite
Games': Counterexamples to Completeness and a Corrected Termination Certificate", on the eSGM of Croenert and
Minner (2024, Operations Research 72(2):816-831): counterexamples, the corrected eSGM (belief pricing), and every
computation of the note, run on one machine.

Preprint: arXiv:2612.13689, https://arxiv.org/abs/2612.13689

Numbering: section and table numbers below follow the Operations Research version of the note, whose e-companion
has Sections EC.1 to EC.4 and Tables EC.1 and EC.2. In the arXiv version these are Appendices A to D and Tables 3
and 4; all other numbers (Examples, Propositions, Remarks, Sections 1 to 6, Tables 1 and 2) are the same.

Standard tools only: Python 3, NumPy, SciPy (>= 1.9), gurobipy (Gurobi, full license).
No lrsnash or other Linux tools; runs on Windows, macOS and Linux.

Any Python with these packages works (conda environment, venv, or a Jupyter kernel); `run_all.py`
starts every sub-step with the same interpreter that runs it.

From Jupyter: open `run_all.ipynb` in this folder with the kernel that has Gurobi, and run its cells
(environment, license check, smoke test, full run in the background, progress).

From a terminal, with the Python that has Gurobi:
```
python run_all.py --stages env # versions and Gurobi license check only
python run_all.py --quick      # smoke test of stages A to D, about 1 minute, writes results_quick/
python run_all.py              # stages A, B, C, V, D, writes results/
python run_all.py --stages D   # one stage (the environment check always runs)
python run_all.py --stages E   # Section EC.3 (lot sizing, facility location), up to about 12 hours; not in the default
```
Keep the computer from sleeping during the full run (Windows: Settings, System, Power, Sleep: Never).

Options: `--workers 16` (stages B and C, whose run times are not reported), `--timed-workers 8`
(stages D and E, whose run times appear in Tables 2, EC.1 and EC.2; 8 matches the 8 performance cores of the
i9-13900F), `--time-limit 1800` (stage D, per method and game).

## Stages

| stage | what | note | folder |
|---|---|---|---|
| env | versions, CPU, Gurobi license (a 3,000-variable test model; stops if the license is size-limited) | | `run_all.py` |
| A | Example 1 (trace, nondegeneracy, exact payoffs, singleton initial samples), Remark 1 (margins, perturbations, added technologies), Proposition 2 (maximizer-only and per-player variants) and the two repairs at the end of Section 3.3 that recover Example 1 (`ex1_repairs.py`), Example 2 (trace), Section 6 (eSGM-PO, eSGM-WM), and the construction of Example 1 by a mixed-integer linear program (`ex1_construct_lp.py`) | Sec. 3, 6, EC.2 | `A_examples/` |
| B | Table 1: 9 rows x 500 random knapsack games with enumerated action sets, and the numbers quoted with it | Sec. 5 | `B_table1/` |
| C | 2,000 random bimatrix games | EC.4 | `C_bimatrix/` |
| V | validation of the corrected eSGM and of the master problem on 210 small games against exact equilibria; validation of the corrected eSGM-WM (Example 1 and the same 210 games) against the maximal welfare over the exact extreme equilibria | EC.1, Sec. 6 | `D_cmsize/validate_small.py`, `D_cmsize/validate_wm.py` |
| D | Table 2 and Table EC.1: 45 knapsack games of the size studied by CM | Sec. 5, EC.1 | `D_cmsize/` |
| E | Lot-sizing and facility location games of CM: brute-force validation on enumerated games, then Table EC.2 (lot sizing, 60 games) and the facility location games with 50 locations (18 runs); requested explicitly with `--stages E` | Sec. 4.2, EC.3 | `E_lotsizing_cfld/` |

Outputs in `results/`: `A/*.out`; `B_summary.txt` (LaTeX rows of Table 1, the numbers quoted in
Section 5, and a game-by-game comparison with the reference run); `C/table_results.json`; `V.log`, `V_wm.log`;
`D/table2_rows.tex`, `D/tableEC1_rows.tex`, `D/summary.txt`, `D/cmsize.jsonl`; `E/val_*.txt`, `E/*.csv`,
`E/summary.txt` (LaTeX rows of Table EC.2 and the facility location runs); `environment.json`,
`timings.json`. Stages A, B and C are compared automatically with `reference_results_cloud/`, and so are the
lot-sizing validation logs of stage E (run times aside).

## Exact equilibria without lrsnash

`lib/exact_ne.py` computes all extreme equilibria of a bimatrix game with integer payoffs in exact
rational arithmetic: iterated elimination of strictly dominated strategies (LP), then vertex enumeration
of the best-response polytopes with exact verification, then completely labeled vertex pairs. It
replaces the lrsnash wrapper of the original scripts with the same output. Checks done in the cloud:
identical to lrsnash on 630 knapsack games and on 400 highly degenerate random games; all 4,500 games
of Table 1 identical to the original lrsnash run (every field of every game); outputs of stage A
identical to the original scripts up to the order in which equilibria are printed.

## Results of the reported run (`results_lab/`)

Stage D (Table 2, Table EC.1) as reported in the note: `results_lab/D/cmsize.jsonl` (the last row of each game
counts) and the generated table rows; `results_lab/B_summary.txt` for Table 1; `results_lab/V.log` and
`results_lab/V_wm.log` for stage V (`V_wm.log` from a run of stage V on 2026-11-26 on the same machine).

Stage E (Section EC.3), run on 2026-12-07 and 2026-12-08 on the same machine with
`E_lotsizing_cfld/run_ec3.py` (8 workers, one Gurobi thread each): `results_lab/E/ls_active.csv`,
`ls_setup.csv` (Table EC.2), `cfld_local.csv`, `cfld_bucket.csv` (facility location games with 50 locations).
`python E_lotsizing_cfld/summarize.py results_lab/E` prints the rows of Table EC.2 and the runs behind the
facility location paragraph. The three runs with budgets (40, 40) exceeded the memory of the machine
(`cfld_local_out_of_memory.csv`). A run that stopped at the time limit in the master problem reports in `n_eq` the
supports found until then.

## Reference results (`reference_results_cloud/`)

Cloud machine (Intel Xeon 2.1 GHz, 2 cores), Python 3, NumPy 2.5, SciPy 1.18, Gurobi 13.0.3 with a
size-limited license. A, B, C, V complete (`A/ex1_repairs.out` added 2026-12-04). `V_wm.log` (output of `D_cmsize/validate_wm.py`) was produced later
(2026-11-26) on a cloud machine with Gurobi 14.0.0 and a size-limited license. `D_pilot_size_limited_license.jsonl` is the earlier stage-D run;
6 of its 45 games were not solved (5 because of the license, 1 time limit), so stage D must be rerun here.
`E/` (2026-12-07 and 2026-12-08, Gurobi 14.0.0, size-limited license): the brute-force validation logs of stage E
(`val_ls_T10.txt` has two of its three games; `val_cfld_L10.txt` stops at the fourth game, which exceeds the license)
and the lot-sizing runs with T = 10 and 20 (`ls_*_T10_20.csv`), whose sample sizes and equilibria equal those of the
lab run.

## Run time (measured)

Intel Core i9-13900F, Windows, Python 3.11.5, NumPy 2.4.3, SciPy 1.17.1, Gurobi 13.0.0, 2026-10-16
(`--workers 16`, `--timed-workers 8`): A 121 s, B 65 s, C 74 s, V 24 s, D 5,403 s (1.5 h).
Stage V again on 2026-11-26 with `validate_wm.py` added: `validate_small.py` 22 s, `validate_wm.py` 30 s; both
outputs identical to `reference_results_cloud/` (apart from run times).
Stage D dominates; 4 of its 45 games reach the time limit of 1,800 s (|I| = 30, m = 3, 7, 8, 9).
Stage E (2026-12-07 and 2026-12-08, 8 workers): dominated by the facility location runs, with a limit of 4 hours each.
A, B and C were identical to `reference_results_cloud/`.

## Folders

- `lib/`: `exact_ne.py` (new), `knap.py` (original knapsack eSGM code, lrsnash replaced), `esgm_variants.py`
  (bimatrix eSGM and pricing LP, unchanged), `small.py` (helpers from the original example scripts, unchanged).
- `A_examples/`: the original scripts of `knapsack_final/` (`kprime.py` with Example 1, `k1p_checks.py`,
  `margin.py`, `trace_k2.py`, `po_wm.py`), with imports changed only, and `ex1_repairs.py` (added 2026-12-04):
  the variants of Proposition 2 combined, and the per-player pure test adding all components of the tested
  profile; both recover e_2 and e_3 of Example 1, and the note claims no completeness guarantee for them.
  The scripts use Example 1 of the current version of the note, v^1 = (-1, 2, 1), c^12 = (6, -2, 6),
  v^2 = (0, 1, 4), c^21 = (3, 4, -6), constructed with a linear program and reproduced by
  `ex1_construct_lp.py` (added 2026-12-08), which builds the mixed-integer linear program of Section EC.2
  and checks every solution exactly. In `ex1_margin.py`, a
  profile that violates CM (21) contributes only its largest violation to the smallest margin.
- `B_table1/`: `table_knap.py` and `undominated_fraction.py` merged and run in parallel over games
  (same generators and seeds: 700 + |I| for class CM, 800 + |I| for class Single); `summarize_table1.py`.
- `C_bimatrix/`: `table.py` run in parallel over games (same seed 20261004).
- `D_cmsize/`: the `cmnote` code (corrected eSGM, eSGM, master problem, certification), `run_cmsize.py`
  (parallel version of `run_pilot.py`), `validate_small.py`, and the table scripts.
  `methods.corrected_wm` (added 2026-11-26) is the corrected eSGM-WM: the pricing certificate of `corrected`,
  then one master problem with the welfare objective (`master.solve_master(..., welfare=True)`, which drops the
  lower bound `phi >= EPS (1 - b)` used for the enumeration by supports). It is validated by `validate_wm.py`.
  `D_cmsize/ipgsolve/` is the package used by these scripts: the game class, the best-response oracle, the
  certification of mixed profiles, and the eSGM of CM (subproblems I and II, and `solve_esgm` with its own master
  problem `esgm._master`, which `methods.py` does not use; see `master.py` and the docstring of `esgm._master`).

- `E_lotsizing_cfld/` (added 2026-12-08): the corrected eSGM (pricing only, Remark 2) for two games of CM.
  `core.py`: Gurobi settings, the sample, the master problem (IESDS, then MIP-Nash with one equilibrium per
  support), the corrected eSGM loop, and brute-force helpers. `lotsizing.py`: the competitive lot-sizing game of
  CM (their Section EC.5) with the exact pricing problem of Section EC.3 (competitor beliefs as node flows of the
  state network) and best responses by dynamic programming; `market="setup"` is the literal reading of CM (EC.8)
  ("Setup in period t" in Table EC.2), `market="active"` lets every player that has set up at or before t form the
  price, also when her quantity under CM (EC.7) is zero ("Setup at or before t"). `cfld.py`: the facility location and design
  game of CM (their Section 3.2) on synthetic instances (the benchmark data of Beresnev (2018) used by CM are not
  included), with two sound outer relaxations of the pricing problem: `local` (local configurations per customer,
  consistent through the competitor's mean decision; customers with more than `max_configs` local configurations
  fall back to buckets) and `bucket` (competitor attractions grouped into intervals). `validate_lotsizing.py` and
  `validate_cfld.py` enumerate all strategies of small games and check that the final sample equals (lot sizing)
  or contains (facility location) the set U^p of strategies that are not strictly dominated, and that the
  equilibrium supports equal those of the full game. `run_ec3.py` runs the batch of Section EC.3 in parallel;
  finished jobs are appended to the CSV files at once and skipped on a restart. `run_lotsizing.py` and
  `run_cfld.py` run single settings; `summarize.py` prints Table EC.2. Every returned equilibrium is certified
  against the full game by an exact best response (dynamic programming for lot sizing, a MILP for facility location).

## Citation and license

If you use this code, please cite the note:

H. Lee and R. Hildebrand (2026). A Note on "Equilibrium Identification and Selection in Finite Games":
Counterexamples to Completeness and a Corrected Termination Certificate. arXiv:2612.13689.
https://arxiv.org/abs/2612.13689

```bibtex
@misc{LeeHildebrand2026eSGM,
  author        = {Lee, Hyunwoo and Hildebrand, Robert},
  title         = {A Note on ``{Equilibrium Identification and Selection in Finite Games}'': Counterexamples to
                   Completeness and a Corrected Termination Certificate},
  year          = {2026},
  eprint        = {2612.13689},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.13689}
}
```

GitHub shows the same reference under "Cite this repository" (from `CITATION.cff`).

The code is released under the MIT License (`LICENSE`): it may be used, modified and redistributed freely, provided
that the copyright notice and the license text are kept in all copies or substantial portions of the code.
