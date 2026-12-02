# Analysis plans

Tests whose sample, statistic and decision rule were written down before the relevant data were inspected are called
*pre-specified* in the paper. This directory contains the plan documents in the order in which they were written.

| File | Fixed | Content |
|---|---|---|
| `analysis_plan_orientation_test_2026-11-22.md` | 22 Nov 2026, 17:53 CET | external-field (MOND) test: sample S1, statistic, template, decision rule, controls |
| `supplementary_plan_spin_and_orbital_planes_2026-11-22.md` | 22 Nov 2026, 20:40 CET | sense of rotation (T1), orbital planes (T2), list of splits (T3), dynamical model and its rule |
| `replication_plan_beyond_1kpc_2026-11-22.md` | 22 Nov 2026, 21:01 CET | replication of the plane alignment beyond 1 kpc |
| `addendum_cross_check_other_search_method_2026-11-22.md` | 22 Nov 2026, 21:11 CET | cross-check with the catalogue of Pittordis & Sutherland (2023) |
| `independent_selection_plan_2026-11-23.md` | 23 Nov 2026, 07:43 UTC | independent selection of pairs from the Gaia DR3 source table |
| `gaia_dr4_analysis_plan_2026-11-23.md` | 23 Nov 2026 | analysis fixed for Gaia DR4 (release planned for 2 December 2026) |
| `optical_pairs_null_test_plan_2026-11-23.md` | 23 Nov 2026, 16:35 UTC | null test of the plane alignment with unrelated pairs of stars |
| `gaia_dr4_addendum_optical_pairs_2026-11-23.md` | 23 Nov 2026 | addendum to the DR4 plan: repetition of the null test with unrelated pairs |

`SHA256SUMS_plans.txt` lists the SHA-256 checksums.

Notes

* The four plans of 22 November 2026 were written in German. The files here are English translations; the checksums
  given in their headers and in `SHA256SUMS_plans.txt` are those of the German originals, which are kept by the author.
  The plans of 23 November 2026 were written in English and are included as fixed; their checksums can be verified with
  `sha256sum -c --ignore-missing SHA256SUMS_plans.txt`.
* The plans were not deposited with an external registry. The pre-specification rests on the sequence of the
  documents and of the result files.
* The plans of 22 November quote SHA-256 checksums of the analysis scripts as they were at that time. The scripts in
  `code/` are the same programs with English comments and messages and with location-independent paths; the code itself
  was verified to be identical token by token apart from comments and message strings, and the complete data analysis
  reproduces every number of the original result files. One script, `replicate_5kpc.py`, was changed in three lines after
  the replication plan had been fixed: the 5 kpc catalogue provides equatorial coordinates only, whereas the frozen
  version read Galactic coordinates; the changed lines compute the geometry of the pairs with the rotation matrix that
  had been verified on the discovery catalogue. Selection, statistic and decision rule were not changed.
* `independent_selection_code_2026-11-23.sha256` lists the checksums of the selection code at the time the plan of
  23 November was fixed. Before the production run, `ind_lib.py` (construction of the cell grid) and `ind_run.py`
  (assembly of the star table, size of the output buffer) were changed to reduce their memory consumption; criteria,
  classes and thresholds were not touched, and the unblinding script `ind_analyse.py` is unchanged. The brute-force
  comparison and the injection test (`results/ind_brute_log.txt`, `results/ind_inject_log.txt`) were run with the final
  code.
* `optical_pairs_code_2026-11-23.sha256` lists the checksums of the programs of the null test with unrelated pairs
  (`opt_lib.py`, `opt_run.py`, `opt_analyse.py`) at the time of the measurement; the files in `code/` are these
  versions. The plan was fixed after the numbers of optical pairs per bin had been inspected and before any orientation
  of an optical pair was evaluated. `opt_explore.py` and `opt_close.py` were written after the measurement; their
  results are labelled exploratory in the paper.
