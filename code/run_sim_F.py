"""Run F ('fossil'): binaries start with their major axis IN the Galactic plane (random direction within the plane,
orbital plane rotated randomly about this axis). Question: for how long does such an alignment survive tides and fly-bys?
Usage: run_sim_F.py N tag seed density_factor"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, time, sys
from orbits_enc import integrate_enc

N = int(sys.argv[1]); tag = sys.argv[2]; seed = int(sys.argv[3]); dens = float(sys.argv[4])
rM_pc = 0.03733; vM_kms = 0.3718; tM_yr = 9.817e4
omega = 2 * np.pi * tM_yr / 2.2e8
tide_r = omega ** 2; tide_z = (2 * np.pi * tM_yr / 8.4e7) ** 2
n_p = dens * 0.1 * rM_pc ** 3; gmp = 0.5 / 1.2
sU, sV, sW = [s / vM_kms for s in (49.5, 31.1, 24.0)]
rng = np.random.default_rng(seed)
vv = rng.normal(size=(6000000, 3)) * np.array([sU, sV, sW]); sp = np.linalg.norm(vv, axis=1); vmean = sp.mean()
VT = np.ascontiguousarray(vv[rng.uniform(0, sp.max(), sp.size) < sp][:1000000])
b_lo = 0.3 / rM_pc; b_hi = 2.0 / rM_pc; bfac = 4.0
a = np.exp(rng.uniform(np.log(1.2), np.log(8.0), N))
e = 0.98 * rng.uniform(0, 1, N) ** (1 / 2.3)
phi = rng.uniform(0, 2 * np.pi, N); psi = rng.uniform(0, 2 * np.pi, N)
p = np.column_stack([np.cos(phi), np.sin(phi), np.zeros(N)])                 # major axis in the plane
zp = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(N)])               # z x p
q = np.cos(psi)[:, None] * np.array([0, 0, 1.0])[None, :] + np.sin(psi)[:, None] * zp
M = rng.uniform(0, 2 * np.pi, N); E = M.copy()
for _ in range(80):
    E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
X0 = (a * (np.cos(E) - e))[:, None] * p + (a * np.sqrt(1 - e ** 2) * np.sin(E))[:, None] * q
fac = np.sqrt(1 / a) / (1 - e * np.cos(E))
V0 = (-fac * np.sin(E))[:, None] * p + (fac * np.sqrt(1 - e ** 2) * np.cos(E))[:, None] * q
nsamp = 50
t_end = np.full(N, 5.0e9 / tM_yr); t_burn = np.zeros(N); dt_samp = t_end / nsamp
phase0 = np.zeros(N)       # field axis initially along x; the orientation within the plane is random anyway
t0 = time.time()
OX, OV, cnt, status, nkick = integrate_enc(X0, V0, t_end, t_burn, dt_samp, phase0, 0.02, omega, 2e-4, 2700.0, nsamp,
                                           tide_r, tide_z, n_p, gmp, VT, vmean, b_lo, b_hi, bfac, seed)
print(f"{tag}: {time.time()-t0:.1f} s; status ok/collision/escaped: {[int((status == k).sum()) for k in (0, 1, 2)]}", flush=True)
np.savez_compressed(_WBO + f"/out/sim_{tag}.npz", OX=OX.astype(np.float32), OV=OV.astype(np.float32), cnt=cnt, status=status, a=a, e=e)
