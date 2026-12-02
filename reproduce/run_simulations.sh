#!/bin/bash
# Computes the field tables and ALL orbit simulations of the paper from scratch (optional; about seven hours on two CPU
# cores).  The parameters are those listed in runs.py and in the table of runs of the paper.  Afterwards
# analyse_simulations.sh evaluates the runs.
#
# Usage: reproduce/run_simulations.sh [working directory]
# Approximate run times on two cores: field tables 1 min; two-body table 12 min; A runs 6-11 min each; B 15 min; T 17 and
# 40 min; E 45-60 min each; F 20 min; G 35-70 min each.
set -euo pipefail
source "$(dirname "$0")/common.sh"
workdir "${1:-$PKG/work_simulations}"
cd "$CODE"

step "field of a point mass in the external field (qumond_field.py)"
python3 qumond_field.py | tee "$O/qumond_field_log.txt"
step "direct two-body solution, table for equal masses (qumond_twobody.py)"
python3 qumond_twobody.py table simple 2 | tee "$O/twobody_table_simple_log.txt"
step "runs A: static field axis (prediction template)      usage: run_sim_A.py func f_q N n_periods tag [n_samples seed e_alpha]"
python3 run_sim_A.py newton    0    150000 40 A_newton                      | tee    "$O/log_A.txt"
python3 run_sim_A.py simple    0    150000 40 A_simple_fq0                  | tee -a "$O/log_A.txt"
python3 run_sim_A.py simple    1    150000 40 A_simple_fq1                  | tee -a "$O/log_A.txt"
python3 run_sim_A.py mls       0    150000 40 A_mls_fq0        16 2222      | tee -a "$O/log_A.txt"
python3 run_sim_A.py simple    0    150000 40 A_simple_fq0_e13 16 3333 1.3  | tee -a "$O/log_A.txt"
python3 run_sim_A.py simple    0.25 150000 40 A_simple_fq025   16 4444      | tee -a "$O/log_A.txt"
python3 run_sim_A.py simple_2b 1    150000 40 A_simple_2b      16 5555      | tee -a "$O/log_A.txt"
step "run B: field axis co-rotating with the Galaxy      usage: run_sim_B.py func f_q N tag [T_gyr Tb_gyr seed a_lo]"
python3 run_sim_B.py simple 0 12000 B_simple_fq0 2.0 1.0 4242 0.5 | tee "$O/log_B.txt"
step "runs T: Newton with the Galactic tide      usage: run_sim_T.py func f_q N tag T_gyr Tb_gyr seed a_lo [e_alpha]"
python3 run_sim_T.py newton 0 12000 T_newton     2.0 1.0 777  0.7     | tee    "$O/log_T.txt"
python3 run_sim_T.py newton 0 36000 T_newton_big 5.0 2.0 9090 1.2 1.3 | tee -a "$O/log_T.txt"
step "runs E: Newton with tide and stellar fly-bys      usage: run_sim_E.py N tag T_gyr Tb_gyr seed a_lo e_alpha density_factor"
python3 run_sim_E.py 20000 E_main   5.0 2.0 2024 1.2 1.3 1.0 | tee    "$O/log_E.txt"
python3 run_sim_E.py 20000 E_main_b 5.0 2.0 2025 1.2 1.3 1.0 | tee -a "$O/log_E.txt"
python3 run_sim_E.py 20000 E_dens3  5.0 2.0 3031 1.2 1.3 3.0 | tee -a "$O/log_E.txt"
step "run F: start with the major axes in the plane      usage: run_sim_F.py N tag seed density_factor"
python3 run_sim_F.py 8000 F_fossil 515 1.0 | tee "$O/log_F.txt"
step "runs G: Newton with tide, fly-bys and molecular clouds      usage: run_sim_G.py N tag T_gyr Tb_gyr seed a_lo e_alpha density_factor Sigma_c M_c a_c h_c b_max"
python3 run_sim_G.py 20000 G_main   5.0 2.0 4041 1.2 1.3 1.0 1.7 3e5 18 65 200 | tee    "$O/log_G.txt"
python3 run_sim_G.py 20000 G_main_b 5.0 2.0 4042 1.2 1.3 1.0 1.7 3e5 18 65 200 | tee -a "$O/log_G.txt"
python3 run_sim_G.py 20000 G_up     5.0 2.0 5051 1.2 1.3 1.0 1.7 1e6 33 65 250 | tee -a "$O/log_G.txt"
step "comparison of the run logs with those shipped with the package (run times are ignored)"
python3 "$PKG/reproduce/compare_numbers.py" "$PKG/results" "$O" qumond_field_log.txt twobody_table_simple_log.txt log_A.txt log_B.txt log_T.txt log_E.txt log_F.txt log_G.txt | tee "$O/comparison_runs.txt"
echo; echo "all runs finished; continue with: reproduce/analyse_simulations.sh $W"
