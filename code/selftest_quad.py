"""Self-test of the quadrupole fit on simulated binaries."""
import numpy as np
from wbpa import *
from selftest_geometry import fake_sky
for tag in ("A_newton", "A_simple_fq0"):
    nm, shat, x = fake_sky(tag, 11)
    m = (x >= 0.6) & (x < 8)
    r = quad_fit(nm[m], shat[m], w=eps0(x[m]) / W_REF)
    l, b = vec2lb(r["eigvec"][:, 2])
    print(tag, "Q_xx,Q_yy,Q_xy,Q_xz,Q_yz =", np.round(r["q"], 4), "| eigenvalues", np.round(r["eigval"], 4),
          f"| principal axis (l,b)=({l:.1f},{b:.1f})  chi2(5)={r['chi2']:.1f} (samples correlated)")
