"""Time evolution of the alignment in the fossil run (run_sim_F.py).
Usage: analyse_fossil.py <tag>"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import quad_fit
tag = sys.argv[1]
d = np.load(_WBO + f"/out/sim_{tag}.npz")
OX, OV, cnt, a = d["OX"].astype(float), d["OV"].astype(float), d["cnt"], d["a"]
N, ns, _ = OX.shape
rng = np.random.default_rng(4)
print(f"== {tag}: time evolution of the alignment (start: major axes in the plane). Time per sample: {5000/ns:.0f} Myr")
print("   time [Gyr]       Q_zz for s 1.3-2.6 r_M (10-20 kAU)      s 2.6-5.2 r_M (20-40 kAU)     s 5.2-10 r_M (40-80 kAU)")
for k0, k1 in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 35), (35, 50)]:
    row = f"   {k0*0.1:.1f}-{k1*0.1:.1f}        "
    for lo, hi in [(1.3, 2.6), (2.6, 5.2), (5.2, 10.4)]:
        X = []; orb = []
        for k in range(k0, k1):
            ok = cnt > k
            X.append(OX[ok, k]); V = OV[ok, k]; orb.append(np.where(ok)[0])
        X = np.vstack(X); orb = np.concatenate(orb)
        vals = []
        for rep in range(3):
            n = rng.normal(size=X.shape); n /= np.linalg.norm(n, axis=1)[:, None]
            sp = X - np.sum(X * n, axis=1)[:, None] * n; s = np.linalg.norm(sp, axis=1)
            m = (s >= lo) & (s < hi) & (np.linalg.norm(X, axis=1) < 30)
            q = quad_fit(n[m], sp[m] / s[m][:, None])["q"]; vals.append(-(q[0] + q[1]))
        row += f"{np.mean(vals):+.4f} (n={int(m.sum()):5d})            "
    print(row)
