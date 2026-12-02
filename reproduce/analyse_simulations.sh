#!/bin/bash
# Evaluates the orbit simulations (outputs of run_simulations.sh in <working directory>/out) and compares every number
# with the result files shipped in results/.  Steps whose simulation file is missing are skipped.
#
# Usage: reproduce/analyse_simulations.sh [working directory] [prepared catalogue wb_prepared.npz]
# The optional second argument (output of run_data_chain.sh) is only needed for the last step, the amplitude of the
# measured alignment relative to the template of the direct two-body solution.        Run time: about 25 minutes.
set -uo pipefail
source "$(dirname "$0")/common.sh"
workdir "${1:-$PKG/work_simulations}"
PREP="${2:-}"
cd "$CODE"
have() { for t in "$@"; do [ -s "$O/sim_$t.npz" ] || { echo "   (sim_$t.npz not found - step skipped)"; return 1; }; done; }

step "statistics of the runs with the external field"
for t in A_newton A_simple_fq0 A_simple_fq1 B_simple_fq0 A_simple_2b; do have $t && python3 analyse_sim.py $t | tee "$O/analyse_sim_$t.txt"; done
step "prediction templates"
have A_newton A_simple_fq0 A_simple_fq1 B_simple_fq0 && python3 template.py A_newton A_simple_fq0 A_simple_fq1 B_simple_fq0 | tee "$O/template_log_1.txt"
have A_mls_fq0 A_simple_fq0_e13 A_simple_fq025       && python3 template.py A_mls_fq0 A_simple_fq0_e13 A_simple_fq025       | tee "$O/template_log_2.txt"
have A_simple_2b                                     && python3 template.py A_simple_2b                                     | tee "$O/template_log_3.txt"
step "self-tests of the estimators on mock skies"
python3 selftest_geometry.py | tee "$O/selftest_geometry_log.txt"
python3 selftest_quad.py     | tee "$O/selftest_quad_log.txt"
python3 selftest_spin.py     | tee "$O/selftest_spin_log.txt"
step "tides only"
have T_newton T_newton_big && python3 analyse_tide.py T_newton T_newton_big | tee "$O/analyse_tide_log.txt"
have T_newton_big && python3 analyse_enc.py T_newton_big | tee "$O/enc_tide_big_result.txt"
have T_newton     && python3 analyse_enc.py T_newton     | tee "$O/enc_tide_small_result.txt"
step "tides and stellar fly-bys"
have E_main E_main_b && python3 combine_runs.py E_main_ab E_main E_main_b | tee "$O/combine_log.txt"
have E_main    && python3 analyse_enc.py E_main    | tee "$O/enc_main_result.txt"
have E_main_b  && python3 analyse_enc.py E_main_b  | tee "$O/enc_main_b_result.txt"
have E_main_ab && python3 analyse_enc.py E_main_ab | tee "$O/enc_main_ab_result.txt"
have E_dens3   && python3 analyse_enc.py E_dens3   | tee "$O/enc_dens3_result.txt"
have E_main E_dens3 && python3 flyby_statistics.py "$O" E_main E_dens3 | tee "$O/flyby_statistics.txt"
step "tides, stellar fly-bys and molecular clouds"
have G_main G_main_b && python3 combine_runs.py G_main_ab G_main G_main_b | tee -a "$O/combine_log.txt"
have G_main    && python3 analyse_enc.py G_main    | tee "$O/enc_G_main_result.txt"
have G_main_b  && python3 analyse_enc.py G_main_b  | tee "$O/enc_G_main_b_result.txt"
have G_main_ab && python3 analyse_enc.py G_main_ab | tee "$O/enc_G_main_ab_result.txt"
have G_up      && python3 analyse_enc.py G_up      | tee "$O/enc_G_up_result.txt"
step "start in the plane; sense of rotation"
have F_fossil && python3 analyse_fossil.py F_fossil | tee "$O/analyse_fossil_log.txt"
have T_newton_big E_main && python3 sim_spin_pred.py T_newton_big E_main | tee "$O/sim_spin_pred_log.txt"
step "dry run of the complete analysis on mock catalogues (MOND and Newton)"
if have A_simple_fq0 A_newton; then
    python3 make_fake.py A_simple_fq0 "$O/fake_mond.npz"   1 400000 | tee    "$O/make_fake_log.txt"
    python3 make_fake.py A_newton     "$O/fake_newton.npz" 2 400000 | tee -a "$O/make_fake_log.txt"
    python3 run_pilot.py "$O/fake_mond.npz"   "$O/no_chance_pair_catalogue.npz" "$O/pilot_fake_mond.json"   | tee "$O/pilot_fake_mond_log.txt"
    python3 run_pilot.py "$O/fake_newton.npz" "$O/no_chance_pair_catalogue.npz" "$O/pilot_fake_newton.json" | tee "$O/pilot_fake_newton_log.txt"
fi
step "checks of the field solution; analytic AQUAL cross-check; direct two-body solution"
python3 check_field.py | tee "$O/check_field_log.txt"
python3 aqual_check.py | tee "$O/aqual_check_log.txt"
[ -s "$O/field_simple_2b.npz" ] && python3 qumond_twobody.py simple | tee "$O/twobody_check_simple_log.txt"
if [ -n "$PREP" ] && [ -s "$O/template_profiles_A_simple_2b.json" ]; then
    step "amplitude of the measured alignment relative to the template of the direct two-body solution"
    python3 -I template_v2.py "$PREP" "$O/template_profiles_A_simple_2b.json" "$O/template_v2.json" | tee "$O/template_v2_log.txt"
fi

step "comparison with the results shipped with the package"
if [ -d "$PKG/results" ]; then
    FILES="analyse_sim_A_newton.txt analyse_sim_A_simple_fq0.txt analyse_sim_A_simple_fq1.txt analyse_sim_B_simple_fq0.txt analyse_sim_A_simple_2b.txt
        simstats_A_newton.json simstats_A_simple_fq0.json simstats_A_simple_fq1.json simstats_B_simple_fq0.json simstats_A_simple_2b.json
        template_log_1.txt template_log_2.txt template_log_3.txt template_profiles_A_newton_A_simple_fq0_A_simple_fq1_B_simple_fq0.json
        template_profiles_A_mls_fq0_A_simple_fq0_e13_A_simple_fq025.json template_profiles_A_simple_2b.json
        selftest_geometry_log.txt selftest_quad_log.txt selftest_spin_log.txt analyse_tide_log.txt enc_tide_big_result.txt enc_tide_small_result.txt
        combine_log.txt enc_main_result.txt enc_main_b_result.txt enc_main_ab_result.txt enc_dens3_result.txt flyby_statistics.txt
        enc_G_main_result.txt enc_G_main_b_result.txt enc_G_main_ab_result.txt enc_G_up_result.txt analyse_fossil_log.txt sim_spin_pred_log.txt
        make_fake_log.txt pilot_fake_mond.json pilot_fake_mond_log.txt pilot_fake_newton.json pilot_fake_newton_log.txt
        check_field_log.txt aqual_check_log.txt twobody_check_simple_log.txt twobody_simple.json"
    [ -n "$PREP" ] && FILES="$FILES template_v2.json template_v2_log.txt"
    python3 "$PKG/reproduce/compare_numbers.py" "$PKG/results" "$O" $FILES | tee "$O/comparison_simulations.txt"
fi
