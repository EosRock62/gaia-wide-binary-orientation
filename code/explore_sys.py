"""Exploratory: search for systematic effects in the alignment with the plane.
(1) Jackknife over sky regions. (2) Alignment relative to the direction of proper motion (instead of the plane)?"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np, healpy as hp
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
p = np.load(_WBO + "/out/wb_prepared.npz"); v = np.load(_WBO + "/out/wb_vel.npz")
x, R, th, dist = p["x"], p["R"], p["theta_arcsec"], p["dist"]
nm, shat = p["nm"].astype(float), p["shat"].astype(float)
S1 = (R < 0.1) & (th >= 8.0)
def qz(sel):
    qf = quad_fit(nm[sel], shat[sel]); q, C = qf["q"], qf["cov"]
    b = np.array([-1, -1, 0, 0, 0.0])
    return float(b @ q), float(np.sqrt(b @ C @ b))
W = S1 & (x >= 1.5) & (x < 8)
full = qz(W)
print(f"Wide pairs x 1.5-8: Q_zz = {full[0]:+.4f} ± {full[1]:.4f} (N={int(W.sum())})")
# (1) jackknife: leave out one of 48 sky regions at a time (HEALPix nside=2, Galactic)
pix = hp.vec2pix(2, nm[:, 0], nm[:, 1], nm[:, 2])
vals = []
for k in range(48):
    m = W & (pix != k)
    vals.append(qz(m)[0])
vals = np.array(vals)
jk_err = np.sqrt(47 / 48 * np.sum((vals - vals.mean()) ** 2))
print(f"(1) jackknife over 48 regions: Q_zz between {vals.min():+.4f} and {vals.max():+.4f}; jackknife error {jk_err:.4f} (formal {full[1]:.4f})")
k = np.argmax(np.abs(vals - full[0])); l, b = hp.pix2ang(2, k, lonlat=True)
print(f"    largest influence: region at (l,b)=({l:.0f},{b:.0f}) with {int((W & (pix == k)).sum())} pairs; without it Q_zz = {vals[k]:+.4f}")
# quadrants in longitude
for lab, m in [("l 0-90", (p["l"] < 90)), ("l 90-180", (p["l"] >= 90) & (p["l"] < 180)), ("l 180-270", (p["l"] >= 180) & (p["l"] < 270)), ("l 270-360", p["l"] >= 270)]:
    r = qz(W & m); print(f"    {lab:10s}: N={int((W & m).sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}")

# (2) alignment relative to the proper-motion direction: psi = angle between the separation vector and the systemic motion on the sky
def align_stat(vec, sel, label):
    vt = vec - np.sum(vec * nm, axis=1)[:, None] * nm
    vn = np.linalg.norm(vt, axis=1); u = vt / np.maximum(vn, 1e-12)[:, None]
    c = np.sum(u * shat, axis=1)
    c2 = 2 * c * c - 1.0                                    # cos(2 psi); expectation 0 if independent
    m = sel & (vn > 0)
    print(f"    {label:52s} N={int(m.sum()):6d}  <cos 2psi> = {c2[m].mean():+.4f} ± {np.sqrt(0.5 / m.sum()):.4f}")
    return c2
print("(2) alignment of the separation vector relative to ...")
musys = v["vlsr_t"].astype(float)                           # tangential velocity relative to the local standard of rest
vsun = np.array([11.1, 12.24, 7.25]); vsun_t = vsun[None, :] - (nm @ vsun)[:, None] * nm
vhel = musys - vsun_t                                       # heliocentric tangential velocity (= direction of proper motion)
T = S1 & (x >= 0.1) & (x < 0.6)
for lab, sel in [("wide pairs x 1.5-8", W), ("wide pairs x 2.5-8", S1 & (x >= 2.5) & (x < 8)), ("close pairs x 0.1-0.6 (control)", T)]:
    print("  ", lab)
    c2h = align_stat(vhel, sel, "proper motion (heliocentric)")
    c2l = align_stat(musys, sel, "motion relative to the local standard of rest")
    zt = np.array([0, 0, 1.0])[None, :] - nm[:, 2:3] * nm
    c2z = align_stat(np.tile(np.array([0, 0, 1.0]), (nm.shape[0], 1)), sel, "Galactic north direction on the sky (for comparison)")
# a joint regression of a cos 2phi-like quantity on both predictors is involved; instead:
# alignment with the plane separately for pairs whose proper motion is rather parallel or rather perpendicular to the plane
vt = vhel - np.sum(vhel * nm, axis=1)[:, None] * nm; u = vt / np.linalg.norm(vt, axis=1)[:, None]
zt = np.array([0, 0, 1.0])[None, :] - nm[:, 2:3] * nm; zn = np.linalg.norm(zt, axis=1); zu = zt / np.maximum(zn, 1e-9)[:, None]
cmz = np.abs(np.sum(u * zu, axis=1))                         # |cos| between the proper motion and the north direction on the sky
for lab, m in [("proper motion rather parallel to the plane (|cos|<0.5)", cmz < 0.5), ("proper motion rather perpendicular to the plane (|cos|>=0.5)", cmz >= 0.5)]:
    r = qz(W & m & (np.abs(p["b"]) < 45)); print(f"    |b|<45, {lab:50s}: N={int((W & m & (np.abs(p['b']) < 45)).sum()):6d}  Q_zz = {r[0]:+.4f} ± {r[1]:.4f}")
