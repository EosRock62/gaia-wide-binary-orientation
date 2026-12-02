"""Run E: Newtonian orbits + Galactic tide + fly-bys of field stars.
Usage: run_sim_E.py N tag T_gyr Tb_gyr seed a_lo e_alpha density_factor [sigU sigV sigW in km/s] [tide_factor] [a_hi]"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, time, sys
from orbits import initial_conditions, newton_tables, load_tables
from orbits_enc import integrate_enc

N = int(sys.argv[1]); tag = sys.argv[2]; T_gyr = float(sys.argv[3]); Tb_gyr = float(sys.argv[4]); seed = int(sys.argv[5])
a_lo = float(sys.argv[6]); e_alpha = float(sys.argv[7]); dens = float(sys.argv[8])
sig = [float(v) for v in sys.argv[9:12]] if len(sys.argv) > 11 else [49.5, 31.1, 24.0]
tide_f = float(sys.argv[12]) if len(sys.argv) > 12 else 1.0
# units for M_tot = 1.2 solar masses
rM_pc = 0.03733; vM_kms = 0.3718; tM_yr = 9.817e4
T_gal_yr = 2.2e8; T_z_yr = 8.4e7
omega = 2 * np.pi * tM_yr / T_gal_yr
tide_r = tide_f * omega ** 2; tide_z = tide_f * (2 * np.pi * tM_yr / T_z_yr) ** 2
n_p = dens * 0.1 * rM_pc ** 3            # 0.1 stars per pc^3
gmp = 0.5 / 1.2                          # 0.5 solar masses per field star
sU, sV, sW = [s / vM_kms for s in sig]
rng = np.random.default_rng(seed)
vv = rng.normal(size=(6000000, 3)) * np.array([sU, sV, sW]); sp = np.linalg.norm(vv, axis=1); vmean = sp.mean()
VT = np.ascontiguousarray(vv[rng.uniform(0, sp.max(), sp.size) < sp][:1000000])     # flux-weighted velocities
b_lo = 0.3 / rM_pc; b_hi = 2.0 / rM_pc; bfac = 4.0
a_hi = float(sys.argv[13]) if len(sys.argv) > 13 else 12.0
u, mu, R, T, P, info = load_tables(_WBO + "/out/field_simple.npz", f_q=0.0)
R, T, P = newton_tables(u, mu)
X0, V0, a, e, Per = initial_conditions(N, rng, u, mu, R, a_lo=a_lo, a_hi=a_hi, e_alpha=e_alpha)
nsamp = 40
t_burn = np.full(N, Tb_gyr * 1e9 / tM_yr) * rng.uniform(0.95, 1.05, N)
t_end = np.full(N, T_gyr * 1e9 / tM_yr)
dt_samp = (t_end - t_burn) / nsamp * rng.uniform(0.97, 1.0, N)
phase0 = rng.uniform(0, 2 * np.pi, N)
t0 = time.time()
OX, OV, cnt, status, nkick = integrate_enc(X0, V0, t_end, t_burn, dt_samp, phase0, 0.02, omega, 2e-4, 2700.0, nsamp,
                                           tide_r, tide_z, n_p, gmp, VT, vmean, b_lo, b_hi, bfac, seed)
print(f"{tag}: {time.time()-t0:.1f} s; mean relative velocity {vmean*vM_kms:.1f} km/s; fly-bys per binary (median) {np.median(nkick):.0f}; "
      f"status ok/collision/escaped: {[int((status == k).sum()) for k in (0, 1, 2)]}", flush=True)
np.savez_compressed(_WBO + f"/out/sim_{tag}.npz", OX=OX.astype(np.float32), OV=OV.astype(np.float32),
                    cnt=cnt, status=status, a=a, e=e, nkick=nkick)
