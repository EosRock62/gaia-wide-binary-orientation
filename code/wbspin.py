"""
Sense-of-rotation test: dipole of the orbital angular-momentum directions of wide binaries relative to Galactic axes.
Observable is the line-of-sight component of the angular momentum, L.n = (s x v).n; its sign sigma is the sense of rotation on the sky.
For a dipole distribution p(L^) ~ 1 + d L^.e one has E[sigma | n] = (d/2)(n.e).  Estimator: d = 2 Sum w sigma (n.e) / Sum w (n.e)^2.
Sign: d_z > 0 = angular momentum preferentially towards the north Galactic pole = AGAINST Galactic rotation (retrograde).
"""
import numpy as np

def spin_dipole(nm, sigma, axis, w=None):
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
    c = nm @ axis
    if w is None:
        w = np.ones(c.size)
    den = np.sum(w * c * c)
    d = 2.0 * np.sum(w * sigma * c) / den
    err = 2.0 * np.sqrt(np.sum(w * w * c * c)) / den
    return d, err

def gamma_latitude_slope(nm, sin2g, axis=(0, 0, 1), w=None):
    """Slope of sin^2(gamma) against P2(n.e): positive if orbital planes are preferentially perpendicular to the axis e
    (i.e. parallel to the Galactic plane for e = z)."""
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
    p2 = 1.5 * (nm @ axis) ** 2 - 0.5
    if w is None:
        w = np.ones(p2.size)
    pm = np.sum(w * p2) / np.sum(w); ym = np.sum(w * sin2g) / np.sum(w)
    sxx = np.sum(w * (p2 - pm) ** 2)
    b = np.sum(w * (p2 - pm) * (sin2g - ym)) / sxx
    res = sin2g - ym - b * (p2 - pm)
    err = np.sqrt(np.sum(w * w * (p2 - pm) ** 2 * res ** 2)) / sxx
    return b, err
