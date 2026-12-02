"""
Replication outside the discovery sample: wide binaries beyond 1 kpc
(Shariat, El-Badry & Bhattacharjee 2026, Zenodo 17957444; same search method as El-Badry et al. 2021, different stars).
Usage: python3 -I replicate_5kpc.py <catalogue.fits> <output.json>
"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, numpy as np
from astropy.io import fits
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
from velgeom import pair_geometry   # the catalogue contains RA/Dec only: geometry via the verified rotation matrix

cat, out_f = sys.argv[1], sys.argv[2]
with fits.open(cat, memmap=True) as h:
    t = h[1].data
    names = h[1].columns.names
    need = ["ra1", "dec1", "ra2", "dec2", "parallax1", "parallax2", "parallax_error1", "parallax_error2", "R_chance_align"]
    d = {c: np.array(t[c], float) for c in need if c in names}
    missing = [c for c in need if c not in names]
print("rows:", d["ra1"].size, " missing columns:", missing)
nm, shat, th = pair_geometry(d["ra1"], d["dec1"], d["ra2"], d["dec2"])
w1 = 1 / d["parallax_error1"] ** 2; w2 = 1 / d["parallax_error2"] ** 2
plx = (d["parallax1"] * w1 + d["parallax2"] * w2) / (w1 + w2)
dist = 1000.0 / plx
theta = th * 206264.806
s_au = theta * dist
R = d["R_chance_align"] if "R_chance_align" in d else np.zeros(dist.size)

def qz(sel):
    qf = quad_fit(nm[sel], shat[sel]); q, C = qf["q"], qf["cov"]
    b = np.array([-1, -1, 0, 0, 0.0]); a = np.array([1, -1, 0, 0, 0.0])
    return float(b @ q), float(np.sqrt(b @ C @ b)), float(a @ q), float(np.sqrt(a @ C @ a))

base = (dist > 1000.0) & (R < 0.1) & (theta >= 8.0) & np.isfinite(s_au)
res = {}
print(f"pairs beyond 1 kpc with R<0.1 and angular separation >= 8\": {int(base.sum())}")
P = base & (s_au >= 1e4) & (s_au < 8e4)
r = qz(P)
print(f"MAIN TEST  s = 10-80 kAU, d > 1 kpc: N = {int(P.sum())}   Q_zz = {r[0]:+.4f} ± {r[1]:.4f}   ({r[0]/r[1]:+.1f} sigma from 0; {(r[0]+0.0105)/np.hypot(r[1],0.0019):+.1f} sigma from the discovery value -0.0105)   Q_xx-Q_yy = {r[2]:+.4f} ± {r[3]:.4f}")
res["main"] = [int(P.sum())] + list(r)
C = base & (s_au >= 8e3) & (s_au < 1e4)
if C.sum() > 400:
    r = qz(C); print(f"control    s = 8-10 kAU: N = {int(C.sum())}   Q_zz = {r[0]:+.4f} ± {r[1]:.4f}"); res["control"] = [int(C.sum())] + list(r)
for lo, hi in [(10, 20), (20, 40), (40, 80)]:
    m = base & (s_au >= lo * 1e3) & (s_au < hi * 1e3)
    if m.sum() > 400:
        r = qz(m); print(f"   s {lo}-{hi} kAU: N = {int(m.sum()):6d}   Q_zz = {r[0]:+.4f} ± {r[1]:.4f}"); res[f"s{lo}-{hi}"] = [int(m.sum())] + list(r)
for lo, hi in [(1000, 1500), (1500, 2500), (2500, 5000)]:
    m = P & (dist >= lo) & (dist < hi)
    if m.sum() > 400:
        r = qz(m); print(f"   d {lo}-{hi} pc: N = {int(m.sum()):6d}   Q_zz = {r[0]:+.4f} ± {r[1]:.4f}"); res[f"d{lo}-{hi}"] = [int(m.sum())] + list(r)
# cross-check within 1 kpc (should reproduce the discovery, same stars)
I = (dist <= 1000.0) & (R < 0.1) & (theta >= 8.0) & (s_au >= 1e4) & (s_au < 8e4)
if I.sum() > 400:
    r = qz(I); print(f"cross-check within 1 kpc (same stars as the discovery): N = {int(I.sum())}   Q_zz = {r[0]:+.4f} ± {r[1]:.4f}"); res["inside1kpc"] = [int(I.sum())] + list(r)
json.dump(res, open(out_f, "w"), indent=1)
