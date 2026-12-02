"""Cross-check with the catalogue of Pittordis & Sutherland (2023): different search method, stars within 300 pc.
Usage: python3 -I crosscheck_ps2023.py <table.csv>"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np, pandas as pd
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
from velgeom import pair_geometry
hdr = pd.read_csv(sys.argv[1], nrows=0).columns.tolist()
want = [c for c in hdr if c in ("ra_i1", "dec_i1", "ra_i2", "dec_i2", "rp_AU", "Dvp_kms", "VcNrp_MassEDR3_kms", "distance_i1", "distance_i2", "b_i1")]
print("columns used:", want)
t = pd.read_csv(sys.argv[1], usecols=want)
nm, shat, th = pair_geometry(t["ra_i1"].values.astype(float), t["dec_i1"].values.astype(float), t["ra_i2"].values.astype(float), t["dec_i2"].values.astype(float))
theta = th * 206264.806; rp = t["rp_AU"].values.astype(float)
vt = t["Dvp_kms"].values.astype(float) / t["VcNrp_MassEDR3_kms"].values.astype(float)
print("pairs:", len(t), " separation 10-50 kAU:", int(((rp >= 1e4) & (rp < 5e4)).sum()), " of which vtilde<2.5:", int(((rp >= 1e4) & (rp < 5e4) & (vt < 2.5)).sum()))
def qz(sel):
    qf = quad_fit(nm[sel], shat[sel]); q, C = qf["q"], qf["cov"]; b = np.array([-1, -1, 0, 0, 0.0]); a = np.array([1, -1, 0, 0, 0.0])
    return float(b @ q), float(np.sqrt(b @ C @ b)), float(a @ q), float(np.sqrt(a @ C @ a))
for lab, m in [("TEST 10-50 kAU, vtilde<2.5", (rp >= 1e4) & (rp < 5e4) & (vt < 2.5)), ("10-50 kAU, no velocity cut", (rp >= 1e4) & (rp < 5e4)),
               ("10-50 kAU, vtilde<1.5", (rp >= 1e4) & (rp < 5e4) & (vt < 1.5)),
               ("control 2-8 kAU, vtilde<2.5, theta>=8", (rp >= 2e3) & (rp < 8e3) & (vt < 2.5) & (theta >= 8))]:
    r = qz(m)
    print(f"  {lab:42s}: N={int(m.sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}   Q_xx-Q_yy = {r[2]:+.4f} ± {r[3]:.4f}")
