"""Amplitude of the external-field alignment relative to the prediction of the direct two-body solution.

The pre-specified test (run_pilot.py) uses the template frozen with the analysis plan (wbpa.T_EPS).  This script
repeats the amplitude estimate with templates taken from the orbit run with the direct two-body QUMOND solution
(run A_simple_2b), for the three separation distributions of the template profiles.  It is not pre-specified.

Usage: python3 -I template_v2.py <wb_prepared.npz> <template_profiles_A_simple_2b.json> <output.json>
"""
import os as _os, sys as _sys
import json, numpy as np
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import X_axis, AX

prep_f, prof_f, out_f = _sys.argv[1:4]
d = np.load(prep_f)
x, R, th = d["x"], d["R"], d["theta_arcsec"]
nm, shat = d["nm"].astype(float), d["shat"].astype(float)
S1 = (R < 0.1) & (th >= 8.0) & (x >= 0.1) & (x < 8.0)
prof = json.load(open(prof_f)); edges = np.array(prof["edges"])
res = {}
print("Amplitude relative to the prediction of the direct two-body solution (A = 1: prediction, A = 0: Newton)")
for key, v in prof["res"].items():
    eps = np.array(v["eps"])
    idx = np.clip(np.searchsorted(edges, x[S1], side="right") - 1, 0, eps.size - 1)
    e = eps[idx]
    row = {}
    for name, ax in AX.items():
        X, mu_n = X_axis(nm[S1], shat[S1], ax)
        h = (15.0 / 8.0) * (1.0 - mu_n ** 2) ** 2
        var = (1.0 - mu_n ** 2) ** 2 / 8.0
        den = np.sum(e * e * h)
        row[name] = [float(np.sum(e * X) / den), float(np.sqrt(np.sum(e * e * var)) / den)]
    res[key] = row
    a = row["x (Galactic centre)"]
    print(f"  {key:28s}: A_x = {a[0]:+.3f} ± {a[1]:.3f}  ->  {(1 - a[0]) / a[1]:.1f} sigma below the prediction;"
          f"  A_y = {row['y (rotation)'][0]:+.3f} ± {row['y (rotation)'][1]:.3f}, A_z = {row['z (north Galactic pole)'][0]:+.3f} ± {row['z (north Galactic pole)'][1]:.3f}")
json.dump(res, open(out_f, "w"), indent=1)
