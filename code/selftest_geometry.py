"""End-to-end test of the geometry: simulated binaries (MOND and Newton) are placed at random sky positions,
converted into (l,b) pairs and passed through the same analysis as the real data."""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np
from wbpa import *

def fake_sky(tag, seed, dist_pc=200.0, rM_au=7700.0):
    d = np.load(_WBO + f"/out/sim_{tag}.npz"); ok = d["status"] == 0
    ns = d["OX"].shape[1]; mask = np.arange(ns)[None, :] < d["cnt"][ok][:, None]
    R3 = d["OX"][ok][mask].astype(float)             # separation vector in r_M, x = direction of the GC, z = NGP
    rng = np.random.default_rng(seed)
    n = rng.normal(size=R3.shape); n /= np.linalg.norm(n, axis=1)[:, None]    # sky position (isotropic)
    au_per_pc = 206264.806
    P1 = n * dist_pc * au_per_pc                      # star 1 [AU] in Galactic Cartesian coordinates
    P2 = P1 + R3 * rM_au
    def to_lb(P):
        r = np.linalg.norm(P, axis=1)
        return np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360, np.degrees(np.arcsin(P[:, 2] / r))
    l1, b1 = to_lb(P1); l2, b2 = to_lb(P2)
    nm, shat, th = geometry(l1, b1, l2, b2)
    s_au = th * dist_pc * au_per_pc
    return nm, shat, s_au / rM_au

for tag in ("A_newton", "A_simple_fq0", "B_simple_fq0"):
    nm, shat, x = fake_sky(tag, 5)
    m = (x > 0.1) & (x < 8)
    print(f"{tag}:")
    for name, ax in AX.items():
        A, sig = amplitude(nm[m], shat[m], x[m], ax)
        print(f"   axis {name:24s}: A = {A:+.3f} (formal error {sig:.3f}; samples correlated)")
    for lo, hi in SBINS:
        mm = (x >= lo) & (x < hi)
        vals = [mean_X(nm[mm], shat[mm], ax)[0] for ax in AX.values()]
        print(f"   x {lo}-{hi}: <X_x>={vals[0]:+.5f} <X_y>={vals[1]:+.5f} <X_z>={vals[2]:+.5f}  N={mm.sum()}")
