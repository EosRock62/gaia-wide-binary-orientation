#!/bin/bash
# Null test with unrelated pairs of stars: orientation measurement from the accumulated normal equations shipped with
# the package (data_products/optical_pairs_normal_equations.npz).  The star table is not needed.
#
# Usage: reproduce/analyse_optical_pairs.sh <working directory>
# Run time: a few seconds.
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || { echo "usage: $0 <working directory>"; exit 2; }
workdir "$1"
cd "$CODE"

step "orientation measurement from the accumulated normal equations"
python3 -I -B opt_analyse.py "$PKG/data_products/optical_pairs_normal_equations.npz" "$O/optical_result.json" | tee "$O/optical_result_log.txt"

step "comparison with the results shipped with the package"
python3 "$PKG/reproduce/compare_numbers.py" "$PKG/results" "$O" optical_result_log.txt optical_result.json | tee "$O/comparison_optical_analysis.txt"
