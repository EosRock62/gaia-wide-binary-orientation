"""Sign and artefact test for the sense of rotation: artificial pairs with known angular momentum -> (ra, dec, pm) -> analysis."""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, sys
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from velgeom import *
from wbspin import *

rng = np.random.default_rng(1)
N = 200000
au_pc = 206264.806
def make(Lmode, vsys_kms=50.0, vrel_scale=1.0):
    n = rng.normal(size=(N, 3)); n /= np.linalg.norm(n, axis=1)[:, None]          # Galactic
    d_pc = rng.uniform(80, 300, N)
    P1 = n * d_pc[:, None]
    # separation vector r (pc) and relative velocity v (km/s): circular orbit with prescribed angular momentum
    if Lmode == "north":
        Lhat = np.tile([0.0, 0.0, 1.0], (N, 1))
    elif Lmode == "random":
        Lhat = rng.normal(size=(N, 3)); Lhat /= np.linalg.norm(Lhat, axis=1)[:, None]
    tmp = rng.normal(size=(N, 3)); rhat = tmp - np.sum(tmp * Lhat, axis=1)[:, None] * Lhat; rhat /= np.linalg.norm(rhat, axis=1)[:, None]
    r = rhat * (20000.0 / au_pc)                                                    # 20,000 AU
    v = np.cross(Lhat, rhat) * 0.25 * vrel_scale                                    # km/s, L = r x v parallel to Lhat
    Vs = rng.normal(size=(N, 3)) * vsys_kms
    P2 = P1 + r; V1 = Vs - 0.5 * v; V2 = Vs + 0.5 * v
    def to_obs(P, V):
        Pi = P @ AG; Vi = V @ AG                                                    # Galactic -> ICRS (AG orthogonal)
        dist = np.linalg.norm(Pi, axis=1); nn = Pi / dist[:, None]
        ra = np.degrees(np.arctan2(nn[:, 1], nn[:, 0])) % 360; dec = np.degrees(np.arcsin(nn[:, 2]))
        _, ea, ed = basis(ra, dec)
        k = 4.74047 * dist / 1000.0
        return ra, dec, np.sum(Vi * ea, axis=1) / k, np.sum(Vi * ed, axis=1) / k, dist
    ra1, de1, pa1, pd1, d1 = to_obs(P1, V1); ra2, de2, pa2, pd2, d2 = to_obs(P2, V2)
    nm, shat, th = pair_geometry(ra1, de1, ra2, de2)
    dmu, mpar, mperp, musys, that, _ = rel_motion(ra1, de1, ra2, de2, pa1, pd1, pa2, pd2, nm, shat)
    k = 4.74047 * 0.5 * (d1 + d2) / 1000.0
    return nm, mperp * k, mpar * k

nm, vperp, vpar = make("north")
print("all angular momenta towards the north Galactic pole: d_z = %+.3f (expected +3.0), d_x = %+.3f, d_y = %+.3f" %
      tuple(spin_dipole(nm, np.sign(vperp), ax)[0] for ax in ((0, 0, 1), (1, 0, 0), (0, 1, 0))))
nm, vperp, vpar = make("random")
print("random angular momenta: d_z = %+.4f ± %.4f" % spin_dipole(nm, np.sign(vperp), (0, 0, 1)))
nm, vperp, vpar = make("random", vsys_kms=80.0, vrel_scale=0.0)
print("no relative motion, 80 km/s systemic motion: median |v_perp| = %.5f km/s, median |v_par| = %.5f km/s (perspective effect only along the separation vector)" %
      (np.median(np.abs(vperp)), np.median(np.abs(vpar))))
