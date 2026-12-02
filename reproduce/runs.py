"""Parameters of all orbit simulations of the paper (single source for the reproduction scripts and for the table of runs).
The values are confirmed by recomputing the first orbits of every run against the stored orbit points
(recompute_sample_orbits.py)."""

RUNS = {
    # static field axis (run_sim_A.py):  func, f_q, N, nper, nsamp, seed, e_alpha
    "A_newton":         dict(kind="A", func="newton",    f_q=0.0,  N=150000, nper=40.0, nsamp=16, seed=12345, e_alpha=1.0),
    "A_simple_fq0":     dict(kind="A", func="simple",    f_q=0.0,  N=150000, nper=40.0, nsamp=16, seed=12345, e_alpha=1.0),
    "A_simple_fq1":     dict(kind="A", func="simple",    f_q=1.0,  N=150000, nper=40.0, nsamp=16, seed=12345, e_alpha=1.0),
    "A_mls_fq0":        dict(kind="A", func="mls",       f_q=0.0,  N=150000, nper=40.0, nsamp=16, seed=2222,  e_alpha=1.0),
    "A_simple_fq0_e13": dict(kind="A", func="simple",    f_q=0.0,  N=150000, nper=40.0, nsamp=16, seed=3333,  e_alpha=1.3),
    "A_simple_fq025":   dict(kind="A", func="simple",    f_q=0.25, N=150000, nper=40.0, nsamp=16, seed=4444,  e_alpha=1.0),
    # equal masses with the field table of the direct two-body solution (qumond_twobody.py); that table is already symmetric,
    # so that f_q has no effect; f_q = 1 passes the table on unchanged
    "A_simple_2b":      dict(kind="A", func="simple_2b", f_q=1.0,  N=150000, nper=40.0, nsamp=16, seed=5555,  e_alpha=1.0),
    # field axis co-rotating with the Galaxy (run_sim_B.py):  func, f_q, N, T_gyr, Tb_gyr, seed, a_lo
    "B_simple_fq0":     dict(kind="B", func="simple", f_q=0.0, N=12000, T_gyr=2.0, Tb_gyr=1.0, seed=4242, a_lo=0.5),
    # Newton + Galactic tide (run_sim_T.py):  N, T_gyr, Tb_gyr, seed, a_lo, e_alpha
    "T_newton":         dict(kind="T", N=12000, T_gyr=2.0, Tb_gyr=1.0, seed=777,  a_lo=0.7, e_alpha=1.0),
    "T_newton_big":     dict(kind="T", N=36000, T_gyr=5.0, Tb_gyr=2.0, seed=9090, a_lo=1.2, e_alpha=1.3),
    # Newton + tide + stellar fly-bys (run_sim_E.py):  N, T_gyr, Tb_gyr, seed, a_lo, e_alpha, density factor
    "E_main":           dict(kind="E", N=20000, T_gyr=5.0, Tb_gyr=2.0, seed=2024, a_lo=1.2, e_alpha=1.3, dens=1.0),
    "E_main_b":         dict(kind="E", N=20000, T_gyr=5.0, Tb_gyr=2.0, seed=2025, a_lo=1.2, e_alpha=1.3, dens=1.0),
    "E_dens3":          dict(kind="E", N=20000, T_gyr=5.0, Tb_gyr=2.0, seed=3031, a_lo=1.2, e_alpha=1.3, dens=3.0),
    # start in the plane (run_sim_F.py):  N, seed, density factor
    "F_fossil":         dict(kind="F", N=8000, seed=515, dens=1.0),
    # Newton + tide + stellar fly-bys + molecular clouds (run_sim_G.py):
    #   N, T_gyr, Tb_gyr, seed, a_lo, e_alpha, density factor, Sigma_c [Msun/pc^2], M_c [Msun], a_c [pc], h_c [pc], b_max [pc]
    "G_main":           dict(kind="G", N=20000, T_gyr=5.0, Tb_gyr=2.0, seed=4041, a_lo=1.2, e_alpha=1.3, dens=1.0,
                             Sigma_c=1.7, M_c=3e5, a_c=18.0, h_c=65.0, b_max=200.0),
    "G_main_b":         dict(kind="G", N=20000, T_gyr=5.0, Tb_gyr=2.0, seed=4042, a_lo=1.2, e_alpha=1.3, dens=1.0,
                             Sigma_c=1.7, M_c=3e5, a_c=18.0, h_c=65.0, b_max=200.0),
    "G_up":             dict(kind="G", N=20000, T_gyr=5.0, Tb_gyr=2.0, seed=5051, a_lo=1.2, e_alpha=1.3, dens=1.0,
                             Sigma_c=1.7, M_c=1e6, a_c=33.0, h_c=65.0, b_max=250.0),
}
