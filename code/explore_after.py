"""After unblinding: additional analyses that were not specified in advance (exploratory)."""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
d = np.load(_WBO + "/out/wb_prepared.npz")
x, R, th, dist = d["x"], d["R"], d["theta_arcsec"], d["dist"]
nm, shat = d["nm"].astype(float), d["shat"].astype(float)
S1 = (R < 0.1) & (th >= 8.0) & (x >= 0.1) & (x < 8.0)

def combos(qf):
    q, C = qf["q"], qf["cov"]
    a = np.array([1, -1, 0, 0, 0.0]); b = np.array([-1, -1, 0, 0, 0.0])
    return (a @ q, np.sqrt(a @ C @ a)), (b @ q, np.sqrt(b @ C @ b))

m = S1 & (x >= 0.6)
qf = quad_fit(nm[m], shat[m], w=eps0(x[m]) / W_REF)
(dxy, sxy), (qzz, szz) = combos(qf)
print(f"Template-weighted (x>=0.6): Q_xx - Q_yy = {dxy:+.4f} ± {sxy:.4f}  (QUMOND: +0.060 -> {(0.06-dxy)/sxy:.1f} sigma away);  Q_zz = {qzz:+.4f} ± {szz:.4f} ({qzz/szz:+.1f} sigma)")
print("\nUnweighted quadrupole fit per x bin:")
print("  x bin       N       Q_xx-Q_yy            Q_zz               chi2(5)   principal axis of the largest deviation")
rows = []
for lo, hi in SBINS + [(1.5, 8.0), (2.5, 8.0)]:
    mm = S1 & (x >= lo) & (x < hi)
    qf = quad_fit(nm[mm], shat[mm])
    (dxy, sxy), (qzz, szz) = combos(qf)
    k = np.argmax(np.abs(qf["eigval"])); l, b = vec2lb(qf["eigvec"][:, k])
    rows.append(dict(bin=[lo, hi], n=int(mm.sum()), dxy=[float(dxy), float(sxy)], qzz=[float(qzz), float(szz)], chi2=qf["chi2"]))
    print(f"  {lo:3.1f}-{hi:3.1f} {int(mm.sum()):7d}   {dxy:+.4f} ± {sxy:.4f}   {qzz:+.4f} ± {szz:.4f}   {qf['chi2']:6.1f}   eigenvalue {qf['eigval'][k]:+.4f} at (l,b)=({l:.0f},{b:.0f})")
json.dump(rows, open(_WBO + "/out/explore_quad_bins.json", "w"), indent=1)

print("\nQ_zz for x in 2.5-8 in sub-samples:")
b_g, l_g = d["b"], d["l"]
base = S1 & (x >= 2.5)
for k, s in {"all": np.ones(x.size, bool), "R<0.01": R < 0.01, "d<400": dist < 400, "d>=400": dist >= 400, "|b|>=30": np.abs(b_g) >= 30, "|b|<30": np.abs(b_g) < 30,
             "b>0": b_g > 0, "b<0": b_g < 0, "theta>=40": th >= 40, "mass<1.2": d["mtot"] < 1.2, "mass>=1.2": d["mtot"] >= 1.2,
             "Sigma18<median": d["Sigma18"] < np.nanmedian(d["Sigma18"][S1])}.items():
    mm = base & s
    qf = quad_fit(nm[mm], shat[mm]); (dxy, sxy), (qzz, szz) = combos(qf)
    print(f"   {k:16s} N={int(mm.sum()):6d}  Q_zz = {qzz:+.4f} ± {szz:.4f}   Q_xx-Q_yy = {dxy:+.4f} ± {sxy:.4f}")
# chance pairs for comparison
s = np.load(_WBO + "/out/wb_shift_prepared.npz")
ms = (s["theta_arcsec"] >= 8) & (s["x"] >= 2.5) & (s["x"] < 8) & s["good_shift"]
qf = quad_fit(s["nm"][ms].astype(float), s["shat"][ms].astype(float)); (dxy, sxy), (qzz, szz) = combos(qf)
print(f"   chance pairs x 2.5-8 N={int(ms.sum()):6d}  Q_zz = {qzz:+.4f} ± {szz:.4f}   Q_xx-Q_yy = {dxy:+.4f} ± {sxy:.4f}")
