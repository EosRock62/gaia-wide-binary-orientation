# The widest Gaia binaries are aligned with the Galactic plane, without the centre-ward alignment predicted by the MOND external-field effect

**Baran Dindar** (ORCID [0009-0009-0980-9950](https://orcid.org/0009-0009-0980-9950)), independent researcher, Bielefeld, Germany

Version 1.2, 24 November 2026

This package contains the paper, the analysis plans, the complete code, all result files and scripts that reproduce
every step of the work from public data.

## Summary

* **Result 1: alignment with the Galactic plane.** The projected separation vectors of wide binaries with separations of
  10 to 80 kAU lie preferentially parallel to the Galactic plane: Q_zz = −0.0105 ± 0.0019 in the discovery sample of
  94,665 pairs (found after the fact), −0.0102 ± 0.0027 in a pre-specified replication on 43,561 pairs beyond 1 kpc that
  share no star with the discovery sample, and −0.0104 ± 0.0019 in a pre-specified test on 96,191 pairs selected
  independently from the Gaia DR3 source table. Closer pairs, chance pairs and other axes show nothing. The effect is
  small: near the plane about 51 of 100 pairs lie closer to the plane than to its normal.
* **Null test with unrelated pairs of stars.** Pairs of unrelated stars pass through the same detection and measurement
  as binaries. In a third pre-specified test, 463 million such pairs, weighted to the angular separations, magnitudes
  and latitudes of the binaries, give Q_zz = −0.00003 ± 0.00013: an effect that acts on neighbouring sources irrespective
  of their physical association accounts for less than 3 per cent of the alignment. Closer unrelated pairs show an
  orientation pattern of the Gaia measurement that is tied to the scan directions; between 2 and 4 arcsec it has a
  component along the Galactic plane as large as the alignment of the binaries. It is absent beyond 15 arcsec, and the
  88,228 binaries with larger angular separations show the alignment undiminished (−0.0111 ± 0.0019).
* **Its origin is open.** The Galactic tide, stellar fly-bys and encounters with molecular clouds produce an alignment
  of this kind, but only at one fifth to one half of the observed strength.
* **Result 2: test of the MOND external-field effect.** The alignment was found in a test of modified gravity that needs
  sky positions only. In the MOND field theories QUMOND and AQUAL the external field of the Milky Way makes the potential
  of a wide binary anisotropic, so that the separation vectors should align statistically with the direction of the
  Galactic centre. For 293,741 pairs of the catalogue of El-Badry, Rix & Heintz (2021) the amplitude relative to the
  pre-specified prediction is A = +0.185 ± 0.061 (Newtonian gravity: 0; computed MOND variants: 0.9 to 2.0), and
  Q_xx − Q_yy = −0.0006 ± 0.0047 against a predicted +0.060. The predicted alignment is absent.
* **Gaia DR4.** The analysis to be applied to Gaia DR4 is fixed in `plans/gaia_dr4_analysis_plan_2026-11-23.md`.

## Contents

| Path | Content |
|---|---|
| `paper/wide_binary_orientation.pdf` | the paper |
| `paper/source/` | LaTeX sources; `make_numbers.py` and `make_figures.py` generate every number, table and figure of the paper from `results/` |
| `plans/` | analysis plans with checksums (see `plans/README.md`) |
| `code/` | analysis code (Python): preparation and tests on the catalogues, field solutions, orbit integrations, independent pair selection, null test with unrelated pairs |
| `results/` | all result files (text logs and JSON) on which the paper is based |
| `data_products/` | list of the 226,824 independently selected pairs (Gaia DR3 source identifiers and derived quantities); accumulated normal equations of the 463,648,644 optical pairs |
| `data/` | sources and checksums of the public catalogues (`SOURCES.md`), the mass table used |
| `reproduce/` | scripts that repeat the calculations and compare every number with `results/` |
| `SHA256SUMS.txt` | checksums of all files of the package |

## Requirements

Python 3 with NumPy, SciPy, Numba, Astropy, healpy and Matplotlib (`requirements.txt` lists the versions used);
a Unix shell with the usual tools (`bash`, `gunzip`, `md5sum`, `sha256sum`); pdfLaTeX with `latexmk` for the paper.
All calculations were carried out on two CPU cores with 8 GB of memory.

## Reproduction

All scripts take a working directory as argument, write nothing into the package, and end with a comparison of the
newly computed numbers with the files in `results/` (numbers must agree to a relative 1e-6).

| Step | Command | Needs | Run time |
|---|---|---|---|
| Integrity of the package | `reproduce/verify_checksums.sh` | – | seconds |
| Field solution, sample of every orbit run, AQUAL cross-check, formula checks | `reproduce/run_field_and_orbits.sh WORK1` | – | 15 min |
| Complete analysis of the published catalogues | `reproduce/run_data_chain.sh CATALOGUES WORK2` | four catalogue files (2.2 GB, `data/SOURCES.md`), 4 GB disk | 5 min |
| Independent selection from Gaia DR3 | `reproduce/run_independent_selection.sh WORK3 WORK2/out/wb_prepared.npz` | download of the star table from the ESA Gaia archive (2.2 GB), 6 GB memory, 12 GB disk | 25 min plus download |
| Null test with unrelated pairs of stars | `reproduce/run_optical_pairs.sh WORK3` | star table and pair file of the previous step, download of scan-direction statistics from the ESA Gaia archive (0.9 GB), 5 GB memory | 8 min plus download |
| The same from the accumulated normal equations in `data_products/` | `reproduce/analyse_optical_pairs.sh WORK5` | – | seconds |
| All orbit simulations | `reproduce/run_simulations.sh WORK4` | – | about 7 h |
| Analysis of the simulations | `reproduce/analyse_simulations.sh WORK4 WORK2/out/wb_prepared.npz` | outputs of the previous step | 40 min |
| Paper | `cd paper/source && python3 make_numbers.py && python3 make_figures.py && latexmk -pdf main.tex` | – | 2 min |

Notes

* `reproduce/run_field_and_orbits.sh` recomputes the first 120 orbits of each simulation run with the documented
  parameters (`reproduce/runs.py`) and compares them with the stored orbit points in `reproduce/samples/`. This verifies
  code, parameters and stored results against each other without the complete simulations.
* The simulations are deterministic: a second complete execution reproduces the stored outputs exactly
  (`results/rerun_comparison.json`).
* `reproduce/independent_reanalysis.py` (called by `run_data_chain.sh`) recomputes the main numbers with an
  independently written program directly from the raw catalogues.
* The orientation statistics of the independently selected sample are computed by `code/ind_analyse.py` only; the
  selection scripts print pair counts.
* The null test with unrelated pairs accumulates the normal equations of the quadrupole fit in cells while the pairs are
  found (`code/opt_run.py`); the orientation statistics are computed from these sums by `code/opt_analyse.py` only.
  `data_products/optical_pairs_normal_equations.npz` contains the sums (arrays `acc_all`, `acc_main`, `acc_ctrl` with
  21 numbers per cell, cell layout in `code/opt_lib.py`) and the numbers of binaries per cell (`h_main`, `h_ctrl`).
  `code/opt_explore.py` and `code/opt_close.py` are exploratory analyses written after the measurement.

## Pre-specified and exploratory analyses

The paper distinguishes between tests whose sample, statistic and decision rule were fixed before the relevant data were
inspected and analyses made afterwards. The plan documents are in `plans/`; the plans were not deposited with an
external registry, so that the pre-specification rests on the sequence of the documents and result files. Section 4.4 of
the paper lists what was pre-specified.

## Version history

* 1.2 (24 November 2026): title changed; the previous title was "An alignment of the widest Gaia binaries with the
  Galactic plane, and an orientation test of the MOND external-field effect". Text, results, plans and code are
  unchanged.
* 1.1 (23 November 2026): null test with unrelated pairs of stars added (Section 8 of the paper, plan, code, results,
  reproduction scripts); addendum to the Gaia DR4 plan. All other results are unchanged.
* 1.0 (23 November 2026): first version.

## Licence and citation

Text, figures, plans and results: CC BY 4.0. Code: MIT licence. See `LICENSE.md`. Please cite the paper as given in
`CITATION.cff` and, when using the catalogues, the original sources listed in `data/SOURCES.md`.

This work has made use of data from the European Space Agency (ESA) mission Gaia
(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC).
