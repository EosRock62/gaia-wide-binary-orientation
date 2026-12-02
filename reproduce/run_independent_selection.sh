#!/bin/bash
# Independent selection of wide binaries from the Gaia DR3 source table and the orientation measurement on it
# (Section 7 of the paper; plan plans/independent_selection_plan_2026-11-23.md).
#
# Usage: reproduce/run_independent_selection.sh <working directory> <wb_prepared.npz> [number of parallel queries]
#   <wb_prepared.npz> is the prepared published catalogue written by run_data_chain.sh (<its working directory>/out/);
#   it is needed only for the overlap statistics of the last step.
# Steps: download of the star table (192 queries to the ESA Gaia archive, about 2.2 GB; chunks already present are
# skipped), star table and shifted copy, pair search, validation, class table, injection test, orientation measurement.
# Requirements: about 6 GB of memory and 12 GB of disk space.  Run time without the download: about 25 minutes on two cores.
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -ge 2 ] || { echo "usage: $0 <working directory> <wb_prepared.npz> [number of parallel queries]"; exit 2; }
PREP="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; NW="${3:-3}"
workdir "$1"
S="$W/stars"; T="$W/table"; mkdir -p "$S" "$T"
cd "$CODE"

step "1 download of the star table from the ESA Gaia archive"
python3 gaia_download.py "$S" "$NW"
[ "$(ls "$S"/chunk_*.npz 2>/dev/null | wc -l)" -eq 192 ] || { echo "download incomplete (see $S/download_log.txt) - call the script again to continue"; exit 1; }
step "2 star table, sorted by cells, and shifted copy"
python3 -I -B ind_run.py build "$S" "$MAM" "$T" | tee "$O/ind_build_log.txt"
step "3 pair search and cross search against the shifted copy"
python3 -I -B ind_run.py search "$T" | tee "$O/ind_search_log.txt"
step "4 validation of the grid search against a direct search on six sky patches"
python3 -I -B ind_run.py brute "$T" | tee "$O/ind_brute_log.txt"
step "5 environment and multiplicity filters, class table (no orientation is evaluated)"
python3 -I -B ind_run.py filter "$T" | tee "$O/ind_filter_log.txt"
step "6 injection test"
python3 -I -B ind_run.py inject "$T" | tee "$O/ind_inject_log.txt"
step "7 orientation measurement"
python3 -I -B ind_analyse.py "$T" "$PREP" "$O/ind_result.json" | tee "$O/ind_result_log.txt"
python3 -I -B ind_export.py "$T" "$O/independent_selection_pairs_gaia_dr3.csv.gz"
for f in meta classes sample_summary injection_result; do cp "$T/$f.json" "$O/ind_$f.json"; done
cp "$T/classes.sha256" "$O/ind_classes.sha256"

step "comparison with the results shipped with the package"
{ echo "list of pairs, MD5 (new):       $(cd "$O" && md5sum independent_selection_pairs_gaia_dr3.csv.gz | cut -d' ' -f1)"
  echo "list of pairs, MD5 (reference): $(cd "$PKG/data_products" && md5sum independent_selection_pairs_gaia_dr3.csv.gz | cut -d' ' -f1)"; } | tee "$O/comparison_independent_selection.txt"
python3 "$PKG/reproduce/compare_numbers.py" "$PKG/results" "$O" ind_search_log.txt ind_brute_log.txt ind_filter_log.txt ind_inject_log.txt \
    ind_result_log.txt ind_result.json ind_classes.json ind_sample_summary.json ind_injection_result.json ind_meta.json | tee -a "$O/comparison_independent_selection.txt"
