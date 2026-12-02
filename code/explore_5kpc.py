"""Exploratory analysis of the full catalogue out to 5 kpc (discovery and replication stars together): trend with separation, height above the plane, mass."""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, numpy as np
from astropy.io import fits
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
from velgeom import pair_geometry
with fits.open(_WBO + "/data/shariat/wide_binaries_5kpc_clean.fits", memmap=True) as h:
    t = h[1].data
    d = {c: np.array(t[c], float) for c in ["ra1", "dec1", "ra2", "dec2", "parallax1", "parallax2", "parallax_error1", "parallax_error2", "R_chance_align",
                                             "phot_g_mean_mag1", "phot_g_mean_mag2", "bp_rp1", "bp_rp2"]}
nm, shat, th = pair_geometry(d["ra1"], d["dec1"], d["ra2"], d["dec2"])
w1 = 1 / d["parallax_error1"] ** 2; w2 = 1 / d["parallax_error2"] ** 2
plx = (d["parallax1"] * w1 + d["parallax2"] * w2) / (w1 + w2)
dist = 1000.0 / plx; theta = th * 206264.806; s_au = theta * dist; R = d["R_chance_align"]
zh = np.abs(dist * nm[:, 2] + 20.0)
base = (R < 0.1) & (theta >= 8.0) & np.isfinite(s_au)
def qz(sel):
    qf = quad_fit(nm[sel], shat[sel]); q, C = qf["q"], qf["cov"]
    b = np.array([-1, -1, 0, 0, 0.0]); a = np.array([1, -1, 0, 0, 0.0])
    return float(b @ q), float(np.sqrt(b @ C @ b)), float(a @ q), float(np.sqrt(a @ C @ a))
rows = []
print("Trend with separation (all distances out to 5 kpc):")
for lo, hi in [(2, 3.5), (3.5, 5), (5, 7), (7, 10), (10, 14), (14, 20), (20, 28), (28, 40), (40, 60), (60, 100)]:
    m = base & (s_au >= lo * 1e3) & (s_au < hi * 1e3); r = qz(m)
    rows.append([lo, hi, int(m.sum()), r[0], r[1], r[2], r[3]])
    print(f"   s {lo:5.1f}-{hi:5.1f} kAU: N={int(m.sum()):7d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}   Q_xx-Q_yy = {r[2]:+.4f} ± {r[3]:.4f}")
json.dump(rows, open(_WBO + "/out/qzz_vs_sep_5kpc.json", "w"))
W = base & (s_au >= 1e4) & (s_au < 8e4)
r = qz(W); print(f"Total s 10-80 kAU: N={int(W.sum())}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}  ({r[0]/r[1]:+.1f} sigma)   Q_xx-Q_yy = {r[2]:+.4f} ± {r[3]:.4f}")
qf = quad_fit(nm[W], shat[W]); k = np.argmin(qf["eigval"]); l, b = vec2lb(qf["eigvec"][:, k])
print(f"   axis of the largest deviation: eigenvalue {qf['eigval'][k]:+.4f} at (l,b) = ({l:.0f}, {b:.0f}); chi2 against isotropy = {qf['chi2']:.1f} (5 degrees of freedom)")
print("by height above the plane (s 10-80 kAU):")
for lo, hi in [(0, 100), (100, 250), (250, 500), (500, 1000), (1000, 5000)]:
    m = W & (zh >= lo) & (zh < hi); r = qz(m)
    print(f"   |z| {lo:4d}-{hi:4d} pc: N={int(m.sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}")
print("by Galactic latitude (s 10-80 kAU):")
bg = np.degrees(np.arcsin(nm[:, 2]))
for lo, hi in [(0, 10), (10, 25), (25, 45), (45, 90)]:
    m = W & (np.abs(bg) >= lo) & (np.abs(bg) < hi); r = qz(m)
    print(f"   |b| {lo:2d}-{hi:2d}: N={int(m.sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}")
print("by chance-alignment probability (s 10-80 kAU):")
for lo, hi in [(0, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1)]:
    m = W & (R >= lo) & (R < hi); r = qz(m)
    print(f"   R {lo:g}-{hi:g}: N={int(m.sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}")
# simple, illustrative quantity: fraction of pairs whose separation vector on the sky is closer to the direction of the plane than to its normal (|b| < 30 only)
z = np.array([0, 0, 1.0]); zt = z[None, :] - nm[:, 2:3] * nm; zt /= np.linalg.norm(zt, axis=1)[:, None]
cz = np.abs(np.sum(shat * zt, axis=1))
for lab, m in [("s 10-80 kAU", W), ("s 2-8 kAU (control)", base & (s_au >= 2e3) & (s_au < 8e3))]:
    mm = m & (np.abs(bg) < 30)
    frac = np.mean(cz[mm] < np.cos(np.pi / 4)); err = 0.5 / np.sqrt(mm.sum())
    print(f"illustrative, |b|<30, {lab}: fraction 'rather parallel to the plane' = {100*frac:.2f} % ± {100*err:.2f} %  (chance: 50 %), N={int(mm.sum())}")
