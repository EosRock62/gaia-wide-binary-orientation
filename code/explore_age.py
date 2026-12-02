"""Exploratory (hypothesis-driven): does the alignment with the plane depend on age?  Age proxies:
tangential velocity relative to the local standard of rest, mass of the brighter star."""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
p = np.load(_WBO + "/out/wb_prepared.npz"); v = np.load(_WBO + "/out/wb_vel.npz")
x, R, th, dist = p["x"], p["R"], p["theta_arcsec"], p["dist"]
nm, shat = p["nm"].astype(float), p["shat"].astype(float)
vtan = np.linalg.norm(v["vlsr_t"].astype(float), axis=1); m1 = np.maximum(p["m1"], p["m2"]); zh = np.abs(v["zheight"])
S1 = (R < 0.1) & (th >= 8.0)
def qz(sel):
    qf = quad_fit(nm[sel], shat[sel]); q, C = qf["q"], qf["cov"]
    b = np.array([-1, -1, 0, 0, 0.0]); a = np.array([1, -1, 0, 0, 0.0])
    return float(b @ q), float(np.sqrt(b @ C @ b)), float(a @ q), float(np.sqrt(a @ C @ a))
W = S1 & (x >= 1.5) & (x < 8)
print("Wide pairs (x 1.5-8), N =", int(W.sum()))
print(" by tangential velocity (small = rather young):")
rows = []
for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 45), (45, 70), (70, 500)]:
    m = W & (vtan >= lo) & (vtan < hi)
    r = qz(m); rows.append((0.5 * (lo + min(hi, 100)), r[0], r[1]))
    print(f"   v_tan {lo:3d}-{hi:3d} km/s: N={int(m.sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}   Q_xx-Q_yy = {r[2]:+.4f} ± {r[3]:.4f}")
# weighted linear regression of Q_zz against the median v_tan
vm = []; qq = []; ee = []
for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 45), (45, 70), (70, 500)]:
    m = W & (vtan >= lo) & (vtan < hi); r = qz(m); vm.append(np.median(vtan[m])); qq.append(r[0]); ee.append(r[1])
vm, qq, ee = map(np.array, (vm, qq, ee)); w = 1 / ee ** 2
xb = np.sum(w * vm) / np.sum(w); yb = np.sum(w * qq) / np.sum(w)
slope = np.sum(w * (vm - xb) * (qq - yb)) / np.sum(w * (vm - xb) ** 2); es = 1 / np.sqrt(np.sum(w * (vm - xb) ** 2))
print(f"   trend: dQ_zz/dv_tan = {slope*1e4:+.2f} ± {es*1e4:.2f}  (x 1e-4 per km/s)  -> {slope/es:+.1f} sigma")
print(" by mass of the more massive star (large = rather young):")
for lo, hi in [(0.0, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 3.0)]:
    m = W & (m1 >= lo) & (m1 < hi); r = qz(m)
    print(f"   M1 {lo}-{hi}: N={int(m.sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}   (median v_tan {np.median(vtan[m]):.0f} km/s, median separation {np.median(p['s_au'][m])/1e3:.0f} kAU)")
print(" combination:")
for lab, m in [("young: v_tan<20 and M1>=1.0", W & (vtan < 20) & (m1 >= 1.0)), ("intermediate", W & ~((vtan < 20) & (m1 >= 1.0)) & ~((vtan >= 45) | (m1 < 0.7))),
               ("old: v_tan>=45 or M1<0.7", W & ((vtan >= 45) | (m1 < 0.7)))]:
    r = qz(m)
    print(f"   {lab:28s}: N={int(m.sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}   Q_xx-Q_yy = {r[2]:+.4f} ± {r[3]:.4f}")
print(" control: close pairs (x 0.1-0.6), same split:")
T = S1 & (x >= 0.1) & (x < 0.6)
for lab, m in [("young: v_tan<20 and M1>=1.0", T & (vtan < 20) & (m1 >= 1.0)), ("old: v_tan>=45 or M1<0.7", T & ((vtan >= 45) | (m1 < 0.7)))]:
    r = qz(m)
    print(f"   {lab:28s}: N={int(m.sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}")
print(" trend with separation, separately for young/old (physical separation in 1000 AU):")
young = (vtan < 20) & (m1 >= 1.0); old = (vtan >= 45) | (m1 < 0.7)
for lo, hi in [(2, 5), (5, 10), (10, 20), (20, 40), (40, 100)]:
    b = S1 & (p["s_au"] >= lo * 1e3) & (p["s_au"] < hi * 1e3)
    ry = qz(b & young); ro = qz(b & old)
    print(f"   s {lo:3d}-{hi:3d}: young N={int((b&young).sum()):6d} Q_zz = {ry[0]:+.4f} ± {ry[1]:.4f}    old N={int((b&old).sum()):6d} Q_zz = {ro[0]:+.4f} ± {ro[1]:.4f}")
