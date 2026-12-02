"""
Supplementary analysis according to the supplementary plan of 22 Nov 2026:
T1 sense of rotation (dipole of the angular momenta), T2 orbital planes (gamma-latitude slope), T3 scrutiny of the alignment with the plane.
Usage: python3 -I run_tests2.py <wb_prepared.npz> <wb_vel.npz> <wb_shift_prepared.npz> <output.json>
"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
from wbspin import *

p = np.load(sys.argv[1]); v = np.load(sys.argv[2]); sh = np.load(sys.argv[3]); out_f = sys.argv[4]
x, R, th, dist = p["x"], p["R"], p["theta_arcsec"], p["dist"]
nm, shat = p["nm"].astype(float), p["shat"].astype(float)
v_perp, v_par, e_perp, e_par = v["v_perp"], v["v_par"], v["e_perp"], v["e_par"]
S1 = (R < 0.1) & (th >= 8.0) & (x >= 0.1) & (x < 8.0)
res = {}

def combos(qf):
    q, C = qf["q"], qf["cov"]
    a = np.array([1, -1, 0, 0, 0.0]); b = np.array([-1, -1, 0, 0, 0.0])
    return (float(a @ q), float(np.sqrt(a @ C @ a))), (float(b @ q), float(np.sqrt(b @ C @ b)))

# ---------------- T1 sense of rotation ----------------
print("=== T1 sense of rotation: dipole of the angular-momentum directions (d_z > 0: against Galactic rotation) ===")
sn = np.abs(v_perp) / e_perp
sigma = np.sign(v_perp)
res["T1"] = []
for lo, hi in [(0.1, 0.6), (0.6, 1.5), (1.5, 8.0)]:
    m = S1 & (x >= lo) & (x < hi) & (sn >= 2)
    d = [spin_dipole(nm[m], sigma[m], ax) for ax in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    frac_ccw = float(np.mean(sigma[m] > 0))
    res["T1"].append(dict(bin=[lo, hi], n=int(m.sum()), d=[[float(a), float(b)] for a, b in d], frac_pos=frac_ccw))
    print(f"  x {lo}-{hi}: N={int(m.sum()):6d}  d_x = {d[0][0]:+.4f} ± {d[0][1]:.4f}   d_y = {d[1][0]:+.4f} ± {d[1][1]:.4f}   d_z = {d[2][0]:+.4f} ± {d[2][1]:.4f}"
          f"   (fraction with positive sense on the sky: {frac_ccw:.4f})")
m = S1 & (sn >= 2)
d = spin_dipole(nm[m], sigma[m], (0, 0, 1))
print(f"  all separations: N={int(m.sum())}  d_z = {d[0]:+.4f} ± {d[1]:.4f}")
res["T1_all"] = [int(m.sum()), float(d[0]), float(d[1])]
for cut in (3, 5):
    m = S1 & (x >= 1.5) & (sn >= cut)
    d = spin_dipole(nm[m], sigma[m], (0, 0, 1))
    print(f"  x 1.5-8 with S/N >= {cut}: N={int(m.sum())}  d_z = {d[0]:+.4f} ± {d[1]:.4f}")

# ---------------- T2 orbital planes ----------------
print("\n=== T2 orbital planes: slope of sin^2(gamma) against P2(sin b)  (positive: orbital planes preferentially parallel to the plane) ===")
sn_tot = np.sqrt((v_perp / e_perp) ** 2 + (v_par / e_par) ** 2)
s2g = v_perp ** 2 / (v_perp ** 2 + v_par ** 2)
res["T2"] = []
for lo, hi in [(0.1, 0.6), (0.6, 1.5), (1.5, 8.0)]:
    for cut in (3, 6):
        m = S1 & (x >= lo) & (x < hi) & (sn_tot >= cut)
        b, eb = gamma_latitude_slope(nm[m], s2g[m])
        res["T2"].append(dict(bin=[lo, hi], cut=cut, n=int(m.sum()), slope=float(b), err=float(eb), mean=float(s2g[m].mean())))
        print(f"  x {lo}-{hi}, S/N >= {cut}: N={int(m.sum()):6d}  slope = {b:+.4f} ± {eb:.4f}   (mean sin^2 gamma = {s2g[m].mean():.3f})")

# ---------------- T3 scrutiny of the alignment with the plane (exploratory, list fixed in advance) ----------------
print("\n=== T3 alignment of the separation vectors with the Galactic plane (Q_zz < 0: preferentially parallel to the plane) ===")
vl = v["vlsr_t"].astype(float); vtan = np.linalg.norm(vl, axis=1); zh = np.abs(v["zheight"])
mt = p["mtot"]; btype = p["btype"]; bgal = p["b"]; s_au = p["s_au"]
def q(sel, label, store):
    if sel.sum() < 300:
        print(f"  {label:42s} N={int(sel.sum()):6d}  (too small)"); return
    qf = quad_fit(nm[sel], shat[sel]); (dxy, sxy), (qzz, szz) = combos(qf)
    store[label] = [int(sel.sum()), qzz, szz, dxy, sxy]
    print(f"  {label:42s} N={int(sel.sum()):6d}  Q_zz = {qzz:+.4f} ± {szz:.4f}   Q_xx-Q_yy = {dxy:+.4f} ± {sxy:.4f}")
base0 = (R < 0.1) & (th >= 8.0)
res["T3"] = {}
print(" (a) by physical separation [1000 AU]:")
for lo, hi in [(2, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, 200)]:
    q(base0 & (s_au >= lo * 1e3) & (s_au < hi * 1e3), f"s {lo}-{hi} kAU", res["T3"])
print(" (b) by scaled separation, extended:")
for lo, hi in [(8, 12), (12, 20), (20, 40)]:
    q(base0 & (x >= lo) & (x < hi), f"x {lo}-{hi}", res["T3"])
for (lo, hi) in [(1.5, 2.5), (2.5, 8.0)]:
    B = S1 & (x >= lo) & (x < hi)
    print(f" --- sub-samples for x {lo}-{hi} ---")
    t1, t2 = np.percentile(vtan[B], [33.3, 66.7])
    for lab, sel in [(f"v_tan < {t1:.0f} km/s (rather young)", vtan < t1), (f"v_tan {t1:.0f}-{t2:.0f} km/s", (vtan >= t1) & (vtan < t2)), (f"v_tan > {t2:.0f} km/s (rather old)", vtan >= t2)]:
        q(B & sel, f"x{lo}: " + lab, res["T3"])
    z1, z2 = np.percentile(zh[B], [33.3, 66.7])
    for lab, sel in [(f"|z| < {z1:.0f} pc", zh < z1), (f"|z| {z1:.0f}-{z2:.0f} pc", (zh >= z1) & (zh < z2)), (f"|z| > {z2:.0f} pc", zh >= z2)]:
        q(B & sel, f"x{lo}: " + lab, res["T3"])
    for lab, sel in [("mass < 1.0", mt < 1.0), ("mass 1.0-1.4", (mt >= 1.0) & (mt < 1.4)), ("mass > 1.4", mt >= 1.4),
                     ("main sequence + main sequence only", btype == "MSMS"), ("with a white dwarf", (btype == "WDMS") | (btype == "WDWD")),
                     ("R < 0.001", R < 0.001), ("R 0.001-0.01", (R >= 0.001) & (R < 0.01)), ("R 0.01-0.1", R >= 0.01),
                     ("d < 300 pc", dist < 300), ("d 300-600 pc", (dist >= 300) & (dist < 600)), ("d > 600 pc", dist >= 600),
                     ("|b| < 20", np.abs(bgal) < 20), ("|b| 20-45", (np.abs(bgal) >= 20) & (np.abs(bgal) < 45)), ("|b| > 45", np.abs(bgal) >= 45)]:
        q(B & sel, f"x{lo}: " + lab, res["T3"])
print(" (c) chance pairs (shifted catalogue) for comparison:")
xs, ths, nms, shs, gs, ss = sh["x"], sh["theta_arcsec"], sh["nm"].astype(float), sh["shat"].astype(float), sh["good_shift"], sh["s_au"]
for lo, hi in [(1.5, 2.5), (2.5, 8.0), (8, 20), (20, 40)]:
    sel = gs & (ths >= 8) & (xs >= lo) & (xs < hi)
    if sel.sum() >= 300:
        qf = quad_fit(nms[sel], shs[sel]); (dxy, sxy), (qzz, szz) = combos(qf)
        print(f"  chance pairs x {lo}-{hi}: N={int(sel.sum()):6d}  Q_zz = {qzz:+.4f} ± {szz:.4f}   Q_xx-Q_yy = {dxy:+.4f} ± {sxy:.4f}")
        res["T3"][f"shift x {lo}-{hi}"] = [int(sel.sum()), qzz, szz, dxy, sxy]
json.dump(res, open(out_f, "w"), indent=1)
