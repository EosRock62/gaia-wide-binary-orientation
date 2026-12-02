"""Orientation quadrupole in the runs with the Galactic tide, observed as a mock sky.
Usage: analyse_tide.py <tag> [<tag> ...]"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *

def fake_sky(tag, seed, nrep=4, dist_pc=300.0, rM_au=7700.0, only_ok=True):
    d = np.load(_WBO + f"/out/sim_{tag}.npz")
    ok = (d["status"] == 0) if only_ok else np.ones(d["status"].size, bool)
    ns = d["OX"].shape[1]; mask = np.arange(ns)[None, :] < d["cnt"][ok][:, None]
    R3 = np.tile(d["OX"][ok][mask].astype(float), (nrep, 1))
    rng = np.random.default_rng(seed)
    n = rng.normal(size=R3.shape); n /= np.linalg.norm(n, axis=1)[:, None]
    au = 206264.806
    P1 = n * dist_pc * au; P2 = P1 + R3 * rM_au
    def to_lb(P):
        r = np.linalg.norm(P, axis=1)
        return np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360, np.degrees(np.arcsin(P[:, 2] / r))
    l1, b1 = to_lb(P1); l2, b2 = to_lb(P2)
    nm, shat, th = geometry(l1, b1, l2, b2)
    return nm, shat, th * dist_pc * au / rM_au, np.linalg.norm(R3, axis=1)

def combos(qf):
    q, C = qf["q"], qf["cov"]
    a = np.array([1, -1, 0, 0, 0.0]); b = np.array([-1, -1, 0, 0, 0.0])
    return (a @ q, np.sqrt(a @ C @ a)), (b @ q, np.sqrt(b @ C @ b))

if __name__ == "__main__":
    for tag in sys.argv[1:]:
        nm, shat, x, r3 = fake_sky(tag, 3)
        d = np.load(_WBO + f"/out/sim_{tag}.npz")
        print(f"== {tag}: status ok/collision/escaped = {[int((d['status']==k).sum()) for k in (0,1,2)]}")
        print("  x bin      N(samples)    Q_xx-Q_yy   Q_zz     (formal errors underestimated: samples of one orbit are correlated)")
        for lo, hi in [(0.6, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 8.0), (2.5, 8.0), (8.0, 20.0)]:
            m = (x >= lo) & (x < hi)
            if m.sum() < 500:
                continue
            qf = quad_fit(nm[m], shat[m]); (dxy, sxy), (qzz, szz) = combos(qf)
            print(f"  {lo:4.1f}-{hi:4.1f} {int(m.sum()):9d}   {dxy:+.4f}    {qzz:+.4f}   (± {szz:.4f} formal)")
