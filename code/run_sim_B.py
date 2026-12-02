"""Run B: the external field rotates about the z axis with Galactic rotation (period T_gal).
Usage: run_sim_B.py <newton|simple|mls> f_q N tag [T_gyr] [Tb_gyr] [seed] [a_lo]"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, time, sys
from orbits import *

func = sys.argv[1]; f_q = float(sys.argv[2]); N = int(sys.argv[3]); tag = sys.argv[4]
T_gyr = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0        # total duration
Tb_gyr = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0       # burn-in time
seed = int(sys.argv[7]) if len(sys.argv) > 7 else 4242
a_lo = float(sys.argv[8]) if len(sys.argv) > 8 else 0.5
tM_yr = 1.0e5                 # time unit r_M/v_M for ~1.3 solar masses
T_gal_yr = 2.2e8
omega = 2 * np.pi * tM_yr / T_gal_yr
newton = (func == "newton")
u, mu, R, T, P, info = load_tables(_WBO + f"/out/field_{'simple' if newton else func}.npz", f_q=f_q)
if newton:
    R, T, P = newton_tables(u, mu)
rng = np.random.default_rng(seed)
X0, V0, a, e, Per = initial_conditions(N, rng, u, mu, R, a_lo=a_lo, a_hi=30.0)
nsamp = 40
t_burn = np.full(N, Tb_gyr * 1e9 / tM_yr) * rng.uniform(0.95, 1.05, N)
t_end = np.full(N, T_gyr * 1e9 / tM_yr)
dt_samp = (t_end - t_burn) / nsamp * rng.uniform(0.97, 1.0, N)
phase0 = rng.uniform(0, 2 * np.pi, N)
t0 = time.time()
OX, OV, cnt, status, dE = integrate(X0, V0, t_end, t_burn, dt_samp, phase0, 0.02, u[0], u[1] - u[0],
                                    mu[1] - mu[0], R, T, P, omega, 2e-4, 900.0, nsamp)
print(f"{tag}: {time.time()-t0:.1f} s; status ok/collision/escaped:", [int((status == k).sum()) for k in (0, 1, 2)], flush=True)
np.savez_compressed(_WBO + f"/out/sim_{tag}.npz", OX=OX.astype(np.float32), OV=OV.astype(np.float32),
                    cnt=cnt, status=status, a=a, e=e)
