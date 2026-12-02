"""Run G: Newtonian orbits with the Galactic tide, stellar fly-bys and giant molecular clouds.
Usage: run_sim_G.py N tag T_gyr Tb_gyr seed a_lo e_alpha star_density_factor Sigma_c[Msun/pc^2] M_c[Msun] a_c[pc] [h_c[pc]] [b_max[pc]]
The set-up equals run E (run_sim_E.py) apart from the clouds, so that both runs can be compared directly."""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, time, sys
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from orbits import initial_conditions, newton_tables, load_tables
from orbits_gmc import integrate_gmc

N = int(sys.argv[1]); tag = sys.argv[2]; T_gyr = float(sys.argv[3]); Tb_gyr = float(sys.argv[4]); seed = int(sys.argv[5])
a_lo = float(sys.argv[6]); e_alpha = float(sys.argv[7]); dens = float(sys.argv[8])
Sigma_c = float(sys.argv[9]); M_c = float(sys.argv[10]); a_c = float(sys.argv[11])
h_c = float(sys.argv[12]) if len(sys.argv) > 12 else 45.0
b_max = float(sys.argv[13]) if len(sys.argv) > 13 else 200.0
# units for M_tot = 1.2 solar masses
rM_pc = 0.03733; vM_kms = 0.3718; tM_yr = 9.817e4
T_gal_yr = 2.2e8; T_z_yr = 8.4e7
omega = 2 * np.pi * tM_yr / T_gal_yr
nuz = 2 * np.pi * tM_yr / T_z_yr
tide_r = omega ** 2; tide_z = nuz ** 2
n_p = dens * 0.1 * rM_pc ** 3            # 0.1 stars per pc^3
gmp = 0.5 / 1.2                          # 0.5 solar masses per field star
sig_rel = np.array([49.5, 31.1, 24.0])   # velocity dispersion of field stars relative to the binary [km/s]
sig_star = sig_rel / np.sqrt(2.0)        # velocity dispersion of the binaries themselves (relative to the clouds)
rng = np.random.default_rng(seed)
vv = rng.normal(size=(6000000, 3)) * (sig_rel / vM_kms); sp = np.linalg.norm(vv, axis=1); vmean = sp.mean()
VT = np.ascontiguousarray(vv[rng.uniform(0, sp.max(), sp.size) < sp][:1000000])     # flux-weighted velocities
vh = rng.normal(size=(3000000, 2)) * (sig_star[:2] / vM_kms); sh = np.linalg.norm(vh, axis=1); vhmean = sh.mean()
VH = np.ascontiguousarray(vh[rng.uniform(0, sh.max(), sh.size) < sh][:500000])
b_lo = 0.3 / rM_pc; b_hi = 2.0 / rM_pc; bfac = 4.0
u, mu, R, T, P, info = load_tables(_WBO + "/out/field_simple.npz", f_q=0.0)
R, T, P = newton_tables(u, mu)
X0, V0, a, e, Per = initial_conditions(N, rng, u, mu, R, a_lo=a_lo, a_hi=12.0, e_alpha=e_alpha)
nsamp = 40
t_burn = np.full(N, Tb_gyr * 1e9 / tM_yr) * rng.uniform(0.95, 1.05, N)
t_end = np.full(N, T_gyr * 1e9 / tM_yr)
dt_samp = (t_end - t_burn) / nsamp * rng.uniform(0.97, 1.0, N)
phase0 = rng.uniform(0, 2 * np.pi, N)
Zamp = (sig_star[2] / vM_kms / nuz) * np.sqrt(-2.0 * np.log(rng.uniform(0, 1, N)))   # vertical amplitude (isothermal, harmonic)
phz = rng.uniform(0, 2 * np.pi, N)
sigN = Sigma_c / M_c * rM_pc ** 2
t0 = time.time()
OX, OV, cnt, status, nkick, ncloud, dmin = integrate_gmc(X0, V0, t_end, t_burn, dt_samp, phase0, 0.02, omega, 2e-4, 2700.0, nsamp,
                                                         tide_r, tide_z, n_p, gmp, VT, vmean, b_lo, b_hi, bfac, seed,
                                                         Zamp, phz, nuz, sigN, M_c / 1.2, a_c / rM_pc, h_c / rM_pc, b_max / rM_pc, VH, vhmean)
print(f"{tag}: {time.time()-t0:.1f} s; clouds: Sigma = {Sigma_c} Msun/pc^2, M_c = {M_c:.3g} Msun, a_c = {a_c} pc, h_c = {h_c} pc, b_max = {b_max} pc; "
      f"median vertical amplitude {np.median(Zamp)*rM_pc:.0f} pc; cloud passages per binary (median) {np.median(ncloud):.0f}; "
      f"median closest approach {np.median(dmin)*rM_pc:.1f} pc; fly-bys per binary (median) {np.median(nkick):.0f}; "
      f"status ok/collision/escaped: {[int((status == k).sum()) for k in (0, 1, 2)]}", flush=True)
np.savez_compressed(_WBO + f"/out/sim_{tag}.npz", OX=OX.astype(np.float32), OV=OV.astype(np.float32),
                    cnt=cnt, status=status, a=a, e=e, nkick=nkick, ncloud=ncloud, dmin=dmin)
