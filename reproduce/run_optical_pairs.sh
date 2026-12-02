#!/bin/bash
# Null test of the plane alignment with unrelated pairs of stars (Section 8 of the paper;
# plan plans/optical_pairs_null_test_plan_2026-11-23.md).
#
# Usage: reproduce/run_optical_pairs.sh <working directory>
#   <working directory> is the working directory of run_independent_selection.sh; the star table and the pair file
#   written there (table/, table/ind_pairs.npz) are used.
# Steps: validation of the pair search and of the accumulated normal equations, synthetic sky with and without injected
# aligned pairs, accumulation over all optical pairs of the star table, orientation measurement, exploratory follow-up
# (shape of the quadrupole; close pairs and scan directions, for which the scan-direction statistics of a reference
# subset are downloaded from the ESA Gaia archive: 20 queries, about 0.9 GB in transit, 0.3 GB on disk).
# Requirements: about 5 GB of memory.  Run time: about 8 minutes on two cores plus the download (about 15 minutes).
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || { echo "usage: $0 <working directory>"; exit 2; }
workdir "$1"
T="$W/table"
[ -s "$T/ind_pairs.npz" ] && [ -s "$T/sid.npy" ] || { echo "star table or pair file not found in $T - run run_independent_selection.sh first"; exit 1; }
cd "$CODE"

step "1 validation: grid search against a direct search, accumulated normal equations against the reference fit"
python3 -I -B opt_run.py check "$T" "$T/ind_pairs.npz" "$O" | tee "$O/optical_check_log.txt"
step "2 validation: synthetic sky with uniformly distributed stars, without and with injected aligned pairs"
python3 -I -B opt_run.py synthetic "$T" "$O" | tee "$O/optical_synthetic_log.txt"
step "3 accumulation over all optical pairs (no orientation statistic is printed)"
python3 -I -B opt_run.py run "$T" "$T/ind_pairs.npz" "$O" | tee "$O/optical_run_log.txt"
step "4 orientation measurement"
python3 -I -B opt_analyse.py "$O/optical_acc.npz" "$O/optical_result.json" | tee "$O/optical_result_log.txt"
step "5 exploratory follow-up: shape of the quadrupole"
python3 -I -B opt_explore.py "$O/optical_acc.npz" "$T/ind_pairs.npz" "$O/optical_explore.json" | tee "$O/optical_explore_log.txt"
step "6 exploratory follow-up: close pairs and scan directions"
python3 gaia_scan_download.py "$W/scan"
[ "$(ls "$W/scan"/scan_*.npz 2>/dev/null | wc -l)" -eq 20 ] || { echo "download incomplete (see $W/scan/download_log.txt) - call the script again to continue"; exit 1; }
python3 -I -B opt_close.py "$T" "$T/ind_pairs.npz" "$O/optical_close.json" "$W/scan" | tee "$O/optical_close_log.txt"

step "comparison with the results shipped with the package"
python3 "$PKG/reproduce/compare_numbers.py" "$PKG/results" "$O" optical_check_log.txt optical_check.json optical_synthetic_log.txt optical_synthetic.json \
    optical_run_log.txt optical_result_log.txt optical_result.json optical_explore_log.txt optical_explore.json optical_close_log.txt optical_close.json | tee "$O/comparison_optical_pairs.txt"
