"""Run A: orbits in the static QUMOND field (or Newtonian), isotropic initial conditions, no Galactic rotation.
Usage: run_sim_A.py <newton|simple|mls|...> f_q N n_periods tag [n_samples] [seed] [e_alpha]"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, time, sys, json
from orbits import *

func = sys.argv[1]; f_q = float(sys.argv[2]); N = int(sys.argv[3]); nper = float(sys.argv[4]); tag = sys.argv[5]
nsamp = int(sys.argv[6]) if len(sys.argv) > 6 else 16
seed = int(sys.argv[7]) if len(sys.argv) > 7 else 12345
e_alpha = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
newton = (func == "newton")
u, mu, R, T, P, info = load_tables(_WBO + f"/out/field_{'simple' if newton else func}.npz", f_q=f_q)
if newton:
    R, T, P = newton_tables(u, mu)
rng = np.random.default_rng(seed)
X0, V0, a, e, Per = initial_conditions(N, rng, u, mu, R, a_lo=0.05, a_hi=30.0, e_alpha=e_alpha)
t_burn = 20.0 * Per * rng.uniform(0.8, 1.2, N)
t_end = t_burn + nper * Per
dt_samp = nper * Per / nsamp
phase0 = np.zeros(N)
t0 = time.time()
OX, OV, cnt, status, dE = integrate(X0, V0, t_end, t_burn, dt_samp, phase0, 0.02, u[0], u[1] - u[0],
                                    mu[1] - mu[0], R, T, P, 0.0, 2e-4, 900.0, nsamp)
print(f"{tag}: {time.time()-t0:.1f} s; status ok/collision/escaped:",
      [int((status == k).sum()) for k in (0, 1, 2)], " |dE| median/99%:", np.median(np.abs(dE)), np.percentile(np.abs(dE), 99))
np.savez_compressed(_WBO + f"/out/sim_{tag}.npz", OX=OX.astype(np.float32), OV=OV.astype(np.float32),
                    cnt=cnt, status=status, a=a, e=e)
