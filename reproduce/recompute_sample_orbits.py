"""
Sample recomputation of the orbit simulations.

For every simulation run of the paper the initial conditions are generated again with the documented parameters
(runs.py), the first M orbits are integrated again and compared with the stored orbit points.  Agreement shows that
code, parameters and stored results are consistent with each other.

Usage:  python3 recompute_sample_orbits.py <code directory> <directory with field_*.npz> <directory with sim_*.npz> [M] [output.json] [tag ...]

The third directory may contain the complete simulation files or the samples shipped with the package
(first orbits of every run, files sample_sim_<run>.npz).
"""
import sys, os, json, time
import numpy as np

code_dir, field_dir, sim_dir = sys.argv[1], sys.argv[2], sys.argv[3]
M = int(sys.argv[4]) if len(sys.argv) > 4 else 120
out_json = sys.argv[5] if len(sys.argv) > 5 else None
sys.path.insert(0, code_dir)
from orbits import load_tables, newton_tables, initial_conditions, integrate, integrate_t
from orbits_enc import integrate_enc
from orbits_gmc import integrate_gmc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runs import RUNS      # documented parameters of all runs

rM_pc = 0.03733; vM_kms = 0.3718

def tables(func, f_q):
    newton = (func == "newton")
    u, mu, R, T, P, info = load_tables(os.path.join(field_dir, f"field_{'simple' if newton else func}.npz"), f_q=f_q)
    if newton:
        R, T, P = newton_tables(u, mu)
    return u, mu, R, T, P

def flyby_setup(rng, sig=(49.5, 31.1, 24.0)):
    sU, sV, sW = [s / vM_kms for s in sig]
    vv = rng.normal(size=(6000000, 3)) * np.array([sU, sV, sW]); sp = np.linalg.norm(vv, axis=1); vmean = sp.mean()
    VT = np.ascontiguousarray(vv[rng.uniform(0, sp.max(), sp.size) < sp][:1000000])
    return VT, vmean, 0.3 / rM_pc, 2.0 / rM_pc, 4.0

def rerun(tag, p, m):
    k = p["kind"]
    if k == "A":
        u, mu, R, T, P = tables(p["func"], p["f_q"])
        rng = np.random.default_rng(p["seed"])
        X0, V0, a, e, Per = initial_conditions(p["N"], rng, u, mu, R, a_lo=0.05, a_hi=30.0, e_alpha=p["e_alpha"])
        t_burn = 20.0 * Per * rng.uniform(0.8, 1.2, p["N"])
        t_end = t_burn + p["nper"] * Per
        dt_samp = p["nper"] * Per / p["nsamp"]
        phase0 = np.zeros(p["N"])
        OX, OV, cnt, status, dE = integrate(X0[:m], V0[:m], t_end[:m], t_burn[:m], dt_samp[:m], phase0[:m], 0.02, u[0], u[1] - u[0],
                                            mu[1] - mu[0], R, T, P, 0.0, 2e-4, 900.0, p["nsamp"])
        return OX, OV, cnt, status, a, e
    if k in ("B", "T"):
        tM_yr = 1.0e5; T_gal_yr = 2.2e8; T_z_yr = 8.4e7
        omega = 2 * np.pi * tM_yr / T_gal_yr
        if k == "B":
            u, mu, R, T, P = tables(p["func"], p["f_q"])
            rng = np.random.default_rng(p["seed"])
            X0, V0, a, e, Per = initial_conditions(p["N"], rng, u, mu, R, a_lo=p["a_lo"], a_hi=30.0)
        else:
            u, mu, R, T, P = tables("newton", 0.0)
            rng = np.random.default_rng(p["seed"])
            X0, V0, a, e, Per = initial_conditions(p["N"], rng, u, mu, R, a_lo=p["a_lo"], a_hi=30.0, e_alpha=p["e_alpha"])
        N = p["N"]; nsamp = 40
        t_burn = np.full(N, p["Tb_gyr"] * 1e9 / tM_yr) * rng.uniform(0.95, 1.05, N)
        t_end = np.full(N, p["T_gyr"] * 1e9 / tM_yr)
        dt_samp = (t_end - t_burn) / nsamp * rng.uniform(0.97, 1.0, N)
        phase0 = rng.uniform(0, 2 * np.pi, N)
        if k == "B":
            OX, OV, cnt, status, dE = integrate(X0[:m], V0[:m], t_end[:m], t_burn[:m], dt_samp[:m], phase0[:m], 0.02, u[0], u[1] - u[0],
                                                mu[1] - mu[0], R, T, P, omega, 2e-4, 900.0, nsamp)
        else:
            tide_r = omega ** 2; tide_z = (2 * np.pi * tM_yr / T_z_yr) ** 2
            OX, OV, cnt, status = integrate_t(X0[:m], V0[:m], t_end[:m], t_burn[:m], dt_samp[:m], phase0[:m], 0.02, u[0], u[1] - u[0],
                                              mu[1] - mu[0], R, T, omega, 2e-4, 900.0, nsamp, tide_r, tide_z)
        return OX, OV, cnt, status, a, e
    if k == "E":
        tM_yr = 9.817e4; omega = 2 * np.pi * tM_yr / 2.2e8
        tide_r = omega ** 2; tide_z = (2 * np.pi * tM_yr / 8.4e7) ** 2
        rng = np.random.default_rng(p["seed"])
        VT, vmean, b_lo, b_hi, bfac = flyby_setup(rng)
        n_p = p["dens"] * 0.1 * rM_pc ** 3; gmp = 0.5 / 1.2
        u, mu, R, T, P = tables("newton", 0.0)
        N = p["N"]
        X0, V0, a, e, Per = initial_conditions(N, rng, u, mu, R, a_lo=p["a_lo"], a_hi=12.0, e_alpha=p["e_alpha"])
        nsamp = 40
        t_burn = np.full(N, p["Tb_gyr"] * 1e9 / tM_yr) * rng.uniform(0.95, 1.05, N)
        t_end = np.full(N, p["T_gyr"] * 1e9 / tM_yr)
        dt_samp = (t_end - t_burn) / nsamp * rng.uniform(0.97, 1.0, N)
        phase0 = rng.uniform(0, 2 * np.pi, N)
        OX, OV, cnt, status, nkick = integrate_enc(X0[:m], V0[:m], t_end[:m], t_burn[:m], dt_samp[:m], phase0[:m], 0.02, omega, 2e-4, 2700.0, nsamp,
                                                   tide_r, tide_z, n_p, gmp, VT, vmean, b_lo, b_hi, bfac, p["seed"])
        return OX, OV, cnt, status, a, e
    if k == "F":
        tM_yr = 9.817e4; omega = 2 * np.pi * tM_yr / 2.2e8
        tide_r = omega ** 2; tide_z = (2 * np.pi * tM_yr / 8.4e7) ** 2
        rng = np.random.default_rng(p["seed"])
        VT, vmean, b_lo, b_hi, bfac = flyby_setup(rng)
        n_p = p["dens"] * 0.1 * rM_pc ** 3; gmp = 0.5 / 1.2
        N = p["N"]
        a = np.exp(rng.uniform(np.log(1.2), np.log(8.0), N))
        e = 0.98 * rng.uniform(0, 1, N) ** (1 / 2.3)
        phi = rng.uniform(0, 2 * np.pi, N); psi = rng.uniform(0, 2 * np.pi, N)
        pv = np.column_stack([np.cos(phi), np.sin(phi), np.zeros(N)])
        zp = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(N)])
        q = np.cos(psi)[:, None] * np.array([0, 0, 1.0])[None, :] + np.sin(psi)[:, None] * zp
        Mm = rng.uniform(0, 2 * np.pi, N); E = Mm.copy()
        for _ in range(80):
            E = E - (E - e * np.sin(E) - Mm) / (1 - e * np.cos(E))
        X0 = (a * (np.cos(E) - e))[:, None] * pv + (a * np.sqrt(1 - e ** 2) * np.sin(E))[:, None] * q
        fac = np.sqrt(1 / a) / (1 - e * np.cos(E))
        V0 = (-fac * np.sin(E))[:, None] * pv + (fac * np.sqrt(1 - e ** 2) * np.cos(E))[:, None] * q
        nsamp = 50
        t_end = np.full(N, 5.0e9 / tM_yr); t_burn = np.zeros(N); dt_samp = t_end / nsamp
        phase0 = np.zeros(N)
        OX, OV, cnt, status, nkick = integrate_enc(X0[:m], V0[:m], t_end[:m], t_burn[:m], dt_samp[:m], phase0[:m], 0.02, omega, 2e-4, 2700.0, nsamp,
                                                   tide_r, tide_z, n_p, gmp, VT, vmean, b_lo, b_hi, bfac, p["seed"])
        return OX, OV, cnt, status, a, e
    if k == "G":
        tM_yr = 9.817e4; omega = 2 * np.pi * tM_yr / 2.2e8; nuz = 2 * np.pi * tM_yr / 8.4e7
        tide_r = omega ** 2; tide_z = nuz ** 2
        n_p = p["dens"] * 0.1 * rM_pc ** 3; gmp = 0.5 / 1.2
        sig_rel = np.array([49.5, 31.1, 24.0]); sig_star = sig_rel / np.sqrt(2.0)
        rng = np.random.default_rng(p["seed"])
        vv = rng.normal(size=(6000000, 3)) * (sig_rel / vM_kms); sp = np.linalg.norm(vv, axis=1); vmean = sp.mean()
        VT = np.ascontiguousarray(vv[rng.uniform(0, sp.max(), sp.size) < sp][:1000000])
        vh = rng.normal(size=(3000000, 2)) * (sig_star[:2] / vM_kms); sh = np.linalg.norm(vh, axis=1); vhmean = sh.mean()
        VH = np.ascontiguousarray(vh[rng.uniform(0, sh.max(), sh.size) < sh][:500000])
        b_lo = 0.3 / rM_pc; b_hi = 2.0 / rM_pc; bfac = 4.0
        u, mu, R, T, P = tables("newton", 0.0)
        N = p["N"]
        X0, V0, a, e, Per = initial_conditions(N, rng, u, mu, R, a_lo=p["a_lo"], a_hi=12.0, e_alpha=p["e_alpha"])
        nsamp = 40
        t_burn = np.full(N, p["Tb_gyr"] * 1e9 / tM_yr) * rng.uniform(0.95, 1.05, N)
        t_end = np.full(N, p["T_gyr"] * 1e9 / tM_yr)
        dt_samp = (t_end - t_burn) / nsamp * rng.uniform(0.97, 1.0, N)
        phase0 = rng.uniform(0, 2 * np.pi, N)
        Zamp = (sig_star[2] / vM_kms / nuz) * np.sqrt(-2.0 * np.log(rng.uniform(0, 1, N)))
        phz = rng.uniform(0, 2 * np.pi, N)
        sigN = p["Sigma_c"] / p["M_c"] * rM_pc ** 2
        OX, OV, cnt, status, nkick, ncloud, dmin = integrate_gmc(
            X0[:m], V0[:m], t_end[:m], t_burn[:m], dt_samp[:m], phase0[:m], 0.02, omega, 2e-4, 2700.0, nsamp,
            tide_r, tide_z, n_p, gmp, VT, vmean, b_lo, b_hi, bfac, p["seed"],
            Zamp[:m], phz[:m], nuz, sigN, p["M_c"] / 1.2, p["a_c"] / rM_pc, p["h_c"] / rM_pc, p["b_max"] / rM_pc, VH, vhmean)
        return OX, OV, cnt, status, a, e
    raise ValueError(k)

def find_file(tag):
    for name in (f"sim_{tag}.npz", f"sample_sim_{tag}.npz"):
        f = os.path.join(sim_dir, name)
        if os.path.exists(f):
            return f
    return None

only = [t for t in sys.argv[6:]] if len(sys.argv) > 6 else list(RUNS)
report = {}; all_ok = True
print(f"recomputing the first {M} orbits of every run; comparison with the stored orbit points (stored in single precision)")
for tag in only:
    p = RUNS[tag]; f = find_file(tag)
    if f is None:
        print(f"{tag:18s}: no stored file found - skipped"); continue
    if p["kind"] == "A" and not os.path.exists(os.path.join(field_dir, f"field_{'simple' if p['func'] == 'newton' else p['func']}.npz")):
        print(f"{tag:18s}: field table field_{p['func']}.npz not found - skipped"); continue
    d = np.load(f)
    m = min(M, d["OX"].shape[0])
    t0 = time.time()
    OX, OV, cnt, status, a, e = rerun(tag, p, m)
    sOX, sOV = d["OX"][:m].astype(float), d["OV"][:m].astype(float)
    same_cnt = bool(np.array_equal(cnt, d["cnt"][:m])); same_status = bool(np.array_equal(status, d["status"][:m]))
    same_a = bool(np.allclose(a[:m], d["a"][:m], rtol=0, atol=1e-12)); same_e = bool(np.allclose(e[:m], d["e"][:m], rtol=0, atol=1e-12))
    dx = np.abs(OX - sOX) / (1.0 + np.abs(sOX)); dv = np.abs(OV - sOV) / (1.0 + np.abs(sOV))
    per_orbit = np.maximum(dx.reshape(m, -1).max(axis=1), dv.reshape(m, -1).max(axis=1))      # largest deviation per orbit
    n_exact = int(np.sum(per_orbit < 1e-5))
    ok = same_cnt and same_status and same_a and same_e and n_exact == m
    all_ok &= ok
    report[tag] = dict(params={k: v for k, v in p.items()}, orbits=m, identical_within_storage_precision=n_exact, max_dev=float(per_orbit.max()),
                       same_counts=same_cnt, same_status=same_status, same_a=same_a, same_e=same_e, ok=bool(ok))
    print(f"{tag:18s}: {n_exact:4d} of {m} orbits agree (largest deviation {per_orbit.max():.1e}); initial values a, e equal: {same_a and same_e}; "
          f"number of samples equal: {same_cnt}; final state equal: {same_status}   [{time.time()-t0:.0f} s]  -> {'OK' if ok else 'DEVIATION'}", flush=True)
print("TOTAL:", "all runs agree" if all_ok else "THERE ARE DEVIATIONS")
if out_json:
    json.dump(report, open(out_json, "w"), indent=1)
sys.exit(0 if all_ok else 1)
