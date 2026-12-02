#!/bin/bash
# Recomputes the complete data analysis from the downloaded raw catalogues and compares every number with the
# result files of the package.
#
# Usage:  reproduce/run_data_chain.sh <directory with the four catalogue files> [working directory]
# The four files and their sources are listed in data/SOURCES.md.  Run time: about 2 minutes on two cores; disk space about 4 GB.
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || { echo "usage: $0 <directory with the catalogue files> [working directory]"; exit 2; }
DL="$(cd "$1" && pwd)"
workdir "${2:-$PKG/work_data}"
PS="$DL/CleanedWB_EDR3_Prlx300pc_Gmag20_20230111_Size73087_ZenodoSample.csv"

step "1 checksums of the downloaded catalogues (MD5, as given at Zenodo)"
( cd "$DL" && md5sum -c "$PKG/data/MD5SUMS.txt" )

step "2 decompression"
for f in all_columns_catalog all_columns_catalog_shift wide_binaries_5kpc_clean; do
    [ -s "$D/$f.fits" ] || gunzip -c "$DL/$f.fits.gz" > "$D/$f.fits"
done
mkdir -p "$D/shariat"; ln -sfn "$D/wide_binaries_5kpc_clean.fits" "$D/shariat/wide_binaries_5kpc_clean.fits"   # path expected by explore_5kpc.py
ls -l "$D"/*.fits

cd "$CODE"
PY="python3 -I"
step "3 preparation (blind: sample sizes only)"
$PY prep_data.py "$D/all_columns_catalog.fits" "$MAM" "$O/wb_prepared.npz" | tee "$O/prep_data_log.txt"
$PY prep_data.py "$D/all_columns_catalog_shift.fits" "$MAM" "$O/wb_shift_prepared.npz" --shift | tee "$O/prep_shift_log.txt"
step "4 main test according to the analysis plan (run_pilot.py)"
$PY run_pilot.py "$O/wb_prepared.npz" "$O/wb_shift_prepared.npz" "$O/pilot_dr3.json" | tee "$O/pilot_dr3_log.txt"
step "5 after unblinding: exploratory analyses and injection test"
$PY explore_after.py | tee "$O/explore_after_log.txt"
$PY explore_kin.py | tee "$O/explore_kin_log.txt"
$PY injection_test.py | tee "$O/injection_test_log.txt"
step "6 relative motion (blind) and tests T1 to T3 according to the supplementary plan"
$PY prep2_vel.py "$D/all_columns_catalog.fits" "$O/wb_prepared.npz" "$O/wb_vel.npz" | tee "$O/prep2_vel_log.txt"
$PY run_tests2.py "$O/wb_prepared.npz" "$O/wb_vel.npz" "$O/wb_shift_prepared.npz" "$O/tests2_dr3.json" | tee "$O/tests2_dr3_log.txt"
step "7 replication beyond 1 kpc according to the replication plan"
$PY replicate_5kpc.py "$D/wide_binaries_5kpc_clean.fits" "$O/replication_5kpc.json" | tee "$O/replication_5kpc_log.txt"
step "8 exploratory analyses of the alignment with the plane"
$PY explore_5kpc.py | tee "$O/explore_5kpc_log.txt"
$PY explore_age.py | tee "$O/explore_age_log.txt"
$PY explore_sys.py | tee "$O/explore_sys_log.txt"
$PY crosscheck_ps2023.py "$PS" | tee "$O/crosscheck_ps2023_log.txt"
$PY supplementary_analyses.py "$O/wb_prepared.npz" "$O/wb_vel.npz" "$D/wide_binaries_5kpc_clean.fits" "$MAM" "$O/supplementary.json" | tee "$O/supplementary_log.txt"
if [ -s "$PKG/results/template_profiles_A_simple_2b.json" ]; then
    step "9 amplitude against the prediction of the direct two-body solution"
    $PY template_v2.py "$O/wb_prepared.npz" "$PKG/results/template_profiles_A_simple_2b.json" "$O/template_v2.json" | tee "$O/template_v2_log.txt"
fi
step "10 independent reanalysis with separately written code"
$PY "$PKG/reproduce/independent_reanalysis.py" "$D/all_columns_catalog.fits" "$D/wide_binaries_5kpc_clean.fits" "$MAM" \
    "$O/pilot_dr3.json" "$O/supplementary.json" "$O/replication_5kpc.json" "$O/independent_reanalysis.json" | tee "$O/independent_reanalysis_log.txt"

step "11 comparison with the results of the package"
if [ -d "$PKG/results" ] && [ -n "$(ls "$PKG/results" 2>/dev/null)" ]; then
    python3 "$PKG/reproduce/compare_numbers.py" "$PKG/results" "$O" \
        prep_data_log.txt prep_shift_log.txt pilot_dr3.json pilot_dr3_log.txt explore_after_log.txt explore_quad_bins.json explore_kin_log.txt \
        injection_test_log.txt prep2_vel_log.txt tests2_dr3.json tests2_dr3_log.txt replication_5kpc.json replication_5kpc_log.txt \
        explore_5kpc_log.txt qzz_vs_sep_5kpc.json explore_age_log.txt explore_sys_log.txt crosscheck_ps2023_log.txt supplementary.json supplementary_log.txt \
        template_v2.json template_v2_log.txt independent_reanalysis.json independent_reanalysis_log.txt | tee "$O/comparison_data.txt"
else
    echo "(no directory results/ found for the comparison)"
fi
