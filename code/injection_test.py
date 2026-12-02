"""Injection test on the real sample: real sky positions and separations, artificial position angles.
(a) purely random -> A must come out as 0; (b) with an injected MOND alignment (template) -> A must come out as 1."""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
d = np.load(_WBO + "/out/wb_prepared.npz")
x, R, th = d["x"], d["R"], d["theta_arcsec"]
nm = d["nm"].astype(float)
S1 = (R < 0.1) & (th >= 8.0) & (x >= 0.1) & (x < 8.0)
nm = nm[S1]; x = x[S1]
rng = np.random.default_rng(2026)
gx = np.array([1.0, 0, 0])
gt = gx[None, :] - (nm @ gx)[:, None] * nm               # direction of the Galactic centre in the plane of the sky
sin_psi = np.linalg.norm(gt, axis=1)
e1 = gt / sin_psi[:, None]; e2 = np.cross(nm, e1)
def draw(c):
    # p(phi) ~ 1 + c cos(2 phi), phi = angle to the projected direction of the Galactic centre (rejection sampling)
    phi = rng.uniform(0, np.pi, x.size)
    acc = rng.uniform(0, 1 + np.abs(c), x.size) < 1 + c * np.cos(2 * phi)
    while not acc.all():
        k = ~acc
        phi[k] = rng.uniform(0, np.pi, k.sum())
        acc[k] = rng.uniform(0, 1 + np.abs(c[k]), k.sum()) < 1 + c[k] * np.cos(2 * phi[k])
    return np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
for label, scale in (("random angles", 0.0), ("injected MOND alignment (A=1)", 1.0), ("injected A=0.5", 0.5)):
    res = []
    for it in range(20):
        c = scale * 2 * 3.75 * eps0(x) * sin_psi ** 2      # E[cos 2phi] = c/2 = q0 sin^2(psi), q0 = 3.75 eps0
        shat = draw(c)
        res.append([amplitude(nm, shat, x, ax)[0] for ax in AX.values()])
    res = np.array(res)
    print(f"{label:38s}: A_x = {res[:,0].mean():+.3f} ± {res[:,0].std():.3f} (scatter), A_y = {res[:,1].mean():+.3f}, A_z = {res[:,2].mean():+.3f}")
