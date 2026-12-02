#!/bin/bash
# Checks the calculation of the prediction and the orbit integrators without any catalogue data:
#   (a) the QUMOND field of a point mass is recomputed, compared with the samples of the tables shipped with the package,
#       and its control quantities are printed;
#   (b) the first 120 orbits of every simulation run are integrated again with the documented parameters and compared
#       with the stored orbit points;
#   (c) independent cross-check with the analytic AQUAL potential;
#   (d) the formulae of the paper are checked numerically.
# Usage: reproduce/run_field_and_orbits.sh [working directory]        Run time: about 15 minutes on two CPU cores.
# The run that uses the direct two-body table (A_simple_2b) is included if that table is present in the working directory
# (python3 code/qumond_twobody.py table simple 2, about 12 minutes); otherwise it is skipped.
set -uo pipefail
source "$(dirname "$0")/common.sh"
workdir "${1:-$PKG/work_field}"
cd "$CODE"
status=0

step "a1 field of a point mass in the external field (qumond_field.py)"
python3 qumond_field.py | tee "$O/qumond_field_log.txt"
python3 "$PKG/reproduce/compare_field.py" "$PKG/reproduce/samples" "$O" | tee "$O/comparison_field.txt" || status=1
step "a2 self-force, phantom mass, convergence (check_field.py)"
python3 check_field.py | tee "$O/check_field_log.txt"
step "b sample recomputation of the orbit simulations"
python3 "$PKG/reproduce/recompute_sample_orbits.py" "$CODE" "$O" "$PKG/reproduce/samples" 120 "$O/recompute_sample_orbits.json" | tee "$O/recompute_sample_orbits_log.txt" || status=1
step "c cross-check with the analytic AQUAL potential (aqual_check.py)"
python3 aqual_check.py | tee "$O/aqual_check_log.txt"
step "d numerical check of the formulae"
python3 "$PKG/reproduce/check_formulas.py" "$CODE" "$O/check_formulas.json" | tee "$O/check_formulas_log.txt" || status=1
step "comparison with the results shipped with the package"
python3 "$PKG/reproduce/compare_numbers.py" "$PKG/results" "$O" qumond_field_log.txt check_field_log.txt aqual_check_log.txt check_formulas.json | tee "$O/comparison_field_and_orbits.txt" || status=1
echo; if [ $status -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "AT LEAST ONE CHECK FAILED"; fi
exit $status
