"""Exploratory (after unblinding): orientation quadrupole in kinematically bound sub-samples."""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
from analyse_tide import combos
d = np.load(_WBO + "/out/wb_prepared.npz")
x, R, th, dist, vt, e_vt = d["x"], d["R"], d["theta_arcsec"], d["dist"], d["vt"], d["e_vt"]
nm, shat = d["nm"].astype(float), d["shat"].astype(float)
S1 = (R < 0.1) & (th >= 8.0) & (x >= 0.1) & (x < 8.0)
print("fraction of pairs with a usable velocity (error < 0.5 v_c) for x>=1.5:", np.mean(e_vt[S1 & (x >= 1.5)] < 0.5))
for label, sel in {"x>=1.5, error<0.5, vtilde<1.2 (bound)": (x >= 1.5) & (e_vt < 0.5) & (vt < 1.2),
                   "x>=1.5, error<0.5, vtilde>=1.2": (x >= 1.5) & (e_vt < 0.5) & (vt >= 1.2),
                   "x>=2.5, error<0.5, vtilde<1.2 (bound)": (x >= 2.5) & (e_vt < 0.5) & (vt < 1.2),
                   "x>=2.5, error>=0.5 (velocity unusable)": (x >= 2.5) & (e_vt >= 0.5),
                   "x>=1.5, all": (x >= 1.5)}.items():
    m = S1 & sel
    qf = quad_fit(nm[m], shat[m]); (dxy, sxy), (qzz, szz) = combos(qf)
    A, sig = amplitude(nm[m], shat[m], x[m], (1, 0, 0))
    print(f"  {label:50s} N={int(m.sum()):6d}  Q_xx-Q_yy = {dxy:+.4f} ± {sxy:.4f}   Q_zz = {qzz:+.4f} ± {szz:.4f}   A_x = {A:+.2f} ± {sig:.2f}")
# distribution of vtilde for x >= 1.5 (quality sample): bound?
m = S1 & (x >= 1.5) & (e_vt < 0.3) & (dist < 300)
print("quality sample x>=1.5, d<300pc, error<0.3: N =", int(m.sum()), " fraction vtilde<1.41 (may be bound):", float(np.mean(vt[m] < 1.41)),
      " quantiles of vtilde 16/50/84/95%:", np.round(np.percentile(vt[m], [16, 50, 84, 95]), 2))
