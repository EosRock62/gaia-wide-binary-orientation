"""Checks of the QUMOND field solution: self-force, phantom mass, convergence with resolution."""
import numpy as np
from qumond_field import solve_field

base = solve_field(func="simple", verbose=True)
r = base["r_src"]; ql = base["ql"]
u = np.log(r)
# self-force: (1/3) * integral q_1 dr  (must be ~0: no self-acceleration)
self_force = np.trapezoid(ql[:, 1] * r, u) / 3.0
print("self-force (expected 0):", self_force, " for comparison: a0 scale = 1")
# dipole moment of the phantom mass: p = (1/3)* integral q_1 r^3 dr
p1 = np.trapezoid(ql[:, 1] * r**4, u) / 3.0
print("phantom dipole moment p:", p1)
print("total phantom mass:", np.trapezoid(ql[:, 0] * r**3, u), " expected nu_e(1+K_e/3)-1 =",
      base["info"]["nu_e"]*(1+base["info"]["K_e"]/3)-1)

def tab(sol, rr, m):
    i = np.argmin(np.abs(np.exp(sol["u"]) - rr)); j = np.argmin(np.abs(sol["mu"] - m))
    return sol["R"][i, j], sol["T"][i, j]

variants = {"lmax=120": dict(lmax=120), "n_mu=1536": dict(n_mu=1536), "n_r=12000": dict(n_r=12000),
            "all fine": dict(lmax=120, n_mu=2048, n_r=12000)}
pts = [(0.5, 1.0), (0.9, 0.95), (0.935, 1.0), (1.0, 1.0), (1.0, 0.0), (1.0, -1.0), (1.5, 0.7), (2.0, 1.0), (2.0, 0.0), (3.0, 0.5), (5.0, 1.0)]
print("point (r,mu): baseline R,T | deviations")
res = {k: solve_field(func="simple", verbose=False, **v) for k, v in variants.items()}
for (rr, m) in pts:
    b = tab(base, rr, m)
    s = f"({rr:5.3f},{m:5.2f}) R={b[0]:.5f} T={b[1]:+.5f} |"
    for k in variants:
        v = tab(res[k], rr, m)
        s += f" {k}: dR={v[0]-b[0]:+.1e} dT={v[1]-b[1]:+.1e};"
    print(s)
