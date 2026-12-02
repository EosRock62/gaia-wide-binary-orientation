"""Creates a mock catalogue in the format of prep_data.py from a simulation (dry run of the analysis).
Usage: make_fake.py <tag> <output.npz> <seed> <n_max>"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import geometry

tag, out, seed, nmax = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = np.load(_WBO + f"/out/sim_{tag}.npz"); ok = d["status"] == 0
ns = d["OX"].shape[1]; mask = np.arange(ns)[None, :] < d["cnt"][ok][:, None]
R3 = d["OX"][ok][mask].astype(float); V3 = d["OV"][ok][mask].astype(float)
rng = np.random.default_rng(seed)
# realistic x distribution: weighting such that many close and few wide pairs result (dN/dln x ~ x^-1)
r3 = np.linalg.norm(R3, axis=1)
p = 1.0 / np.maximum(r3, 0.05); p /= p.sum()
idx = rng.choice(r3.size, size=min(nmax, r3.size), replace=False, p=p)
R3, V3 = R3[idx], V3[idx]
n = rng.normal(size=R3.shape); n /= np.linalg.norm(n, axis=1)[:, None]
dist = 1000.0 * rng.uniform(0.001, 1, n.shape[0]) ** (1 / 3.0)
mtot = rng.uniform(0.6, 2.0, n.shape[0]); rM = 7029.0 * np.sqrt(mtot)
au_per_pc = 206264.806
P1 = n * (dist * au_per_pc)[:, None]; P2 = P1 + R3 * rM[:, None]
def to_lb(P):
    r = np.linalg.norm(P, axis=1)
    return np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360, np.degrees(np.arcsin(P[:, 2] / r))
l1, b1 = to_lb(P1); l2, b2 = to_lb(P2)
nm, shat, th = geometry(l1, b1, l2, b2)
s_au = th * dist * au_per_pc
x = s_au / rM
vp = V3 - np.sum(V3 * nm, axis=1)[:, None] * nm
vt = np.linalg.norm(vp, axis=1) * np.sqrt(x)            # in units GM=1: v_c(s) = 1/sqrt(x)
N = x.size
np.savez_compressed(out, x=x, R=np.full(N, 0.01), theta_arcsec=th * 206264.806, dist=dist, nm=nm.astype(np.float32),
                    shat=shat.astype(np.float32), l=l1, b=b1, ecl_lat=rng.uniform(-90, 90, N), btype=np.array(["MSMS"] * N),
                    Sigma18=rng.uniform(0, 1, N), mtot=mtot, vt=vt, e_vt=np.full(N, 0.1), ruwe1=np.ones(N), ruwe2=np.ones(N),
                    good_shift=np.ones(N, bool))
print(tag, "mock catalogue:", N, "pairs")
