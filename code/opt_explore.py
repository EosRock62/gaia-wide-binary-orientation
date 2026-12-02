"""
Optical pairs: exploratory follow-up of the measurement (written after opt_analyse.py had been run; not part of the
pre-specified analysis).  Shape of the orientation quadrupole of the close optical pairs (below 8") and of the binaries:
component along the ecliptic pole, principal axes, and a comparison of the quadrupole of the binaries with two
one-parameter patterns (alignment with the Galactic plane; pattern of the close optical pairs).

Usage: python3 opt_explore.py <optical_acc.npz> <ind_pairs.npz> <output.json>
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opt_lib as O
from ind_lib import AG
from wbpa import geometry, quad_fit, _B

accfile, pairfile, outfile = sys.argv[1], sys.argv[2], sys.argv[3]
EPS = np.radians(23.4392911)
ECL = AG @ np.array([0.0, -np.sin(EPS), np.cos(EPS)])                 # north ecliptic pole, Galactic Cartesian
GAL = np.array([0.0, 0.0, 1.0])


def coeff(a):
    return np.array([a[0] ** 2 - a[2] ** 2, a[1] ** 2 - a[2] ** 2, 2 * a[0] * a[1], 2 * a[0] * a[2], 2 * a[1] * a[2]])


C_Z, C_ECL = coeff(GAL), coeff(ECL)
PLANE = np.array([-0.5, -0.5, 0.0, 0.0, 0.0])                          # Q = diag(-1/2, -1/2, 1): unit Q_zz


def tensor(q):
    return sum(q[j] * _B[j] for j in range(5))


def angle(u, v):
    return float(np.degrees(np.arccos(min(1.0, abs(float(u @ v))))))


def lb(v):
    v = v if v[2] >= 0 else -v
    return [float(np.degrees(np.arctan2(v[1], v[0])) % 360.0), float(np.degrees(np.arcsin(v[2])))]


def describe(lab, n, q, cov, rng):
    """Components along the Galactic and the ecliptic pole; axis of the largest and of the smallest eigenvalue with
    their angles to the two poles (median and 68 per cent interval from the covariance of the fit)."""
    ev, evec = np.linalg.eigh(tensor(q))
    draws = rng.multivariate_normal(q, cov, 4000)
    ang = np.empty((4000, 4))
    for i, x in enumerate(draws):
        e, v = np.linalg.eigh(tensor(x))
        ang[i] = [angle(v[:, 2], ECL), angle(v[:, 2], GAL), angle(v[:, 0], ECL), angle(v[:, 0], GAL)]
    p = np.percentile(ang, [16, 50, 84], axis=0)
    r = dict(label=lab, n=int(n), qzz=[float(C_Z @ q), float(np.sqrt(C_Z @ cov @ C_Z))], qecl=[float(C_ECL @ q), float(np.sqrt(C_ECL @ cov @ C_ECL))],
             eigenvalues=ev.tolist(), axis_largest=lb(evec[:, 2]), axis_smallest=lb(evec[:, 0]),
             largest_to_ecliptic_pole=[angle(evec[:, 2], ECL)] + p[[0, 2], 0].tolist(), largest_to_galactic_pole=[angle(evec[:, 2], GAL)] + p[[0, 2], 1].tolist(),
             smallest_to_ecliptic_pole=[angle(evec[:, 0], ECL)] + p[[0, 2], 2].tolist(), smallest_to_galactic_pole=[angle(evec[:, 0], GAL)] + p[[0, 2], 3].tolist(),
             q=q.tolist(), cov=cov.tolist())
    print(f"  {lab}  (N = {int(n)})")
    print(f"     Q_zz = {r['qzz'][0]:+.5f} +/- {r['qzz'][1]:.5f} ({r['qzz'][0]/r['qzz'][1]:+.1f} sigma);  component along the ecliptic pole = {r['qecl'][0]:+.5f} +/- {r['qecl'][1]:.5f}"
          f" ({r['qecl'][0]/r['qecl'][1]:+.1f} sigma)")
    print(f"     largest eigenvalue {ev[2]:+.5f}, axis (l, b) = ({r['axis_largest'][0]:.1f}, {r['axis_largest'][1]:+.1f}):"
          f" {r['largest_to_ecliptic_pole'][0]:.0f} deg from the ecliptic pole (68%: {p[0,0]:.0f}-{p[2,0]:.0f}), {r['largest_to_galactic_pole'][0]:.0f} deg from the Galactic pole (68%: {p[0,1]:.0f}-{p[2,1]:.0f})")
    print(f"     smallest eigenvalue {ev[0]:+.5f}, axis (l, b) = ({r['axis_smallest'][0]:.1f}, {r['axis_smallest'][1]:+.1f}):"
          f" {r['smallest_to_ecliptic_pole'][0]:.0f} deg from the ecliptic pole (68%: {p[0,2]:.0f}-{p[2,2]:.0f}), {r['smallest_to_galactic_pole'][0]:.0f} deg from the Galactic pole (68%: {p[0,3]:.0f}-{p[2,3]:.0f})")
    return r


rng = np.random.default_rng(20261123)
out = dict(ecliptic_pole_lb=lb(ECL))
print("Exploratory: shape of the orientation quadrupole (not part of the pre-specified analysis)")
print(f"north ecliptic pole: (l, b) = ({out['ecliptic_pole_lb'][0]:.2f}, {out['ecliptic_pole_lb'][1]:+.2f}) deg")
d = np.load(accfile)
T2 = d["acc_all"].reshape(O.SHAPE + (O.NQ,))
print("optical pairs (T2, unweighted)")
out["optical"] = []
fits = {}
for lo, hi in [(0, 1), (1, 2), (0, 2), (2, 4), (4, 12)]:
    row = T2[:, lo:hi].reshape(-1, O.NQ).sum(axis=0)
    N, rhs, F = O.unpack(row)
    q = np.linalg.solve(F, rhs); cov = 0.5 * np.linalg.inv(F)
    fits[(lo, hi)] = (q, cov)
    r = describe(f"theta {O.TH_EDGES[lo]:.0f}-{O.TH_EDGES[hi]:.0f}\"", N, q, cov, rng)
    r["range"] = [float(O.TH_EDGES[lo]), float(O.TH_EDGES[hi])]
    out["optical"].append(r)

print("optical pairs (T2, unweighted): alignment with the Galactic plane fitted alone, Q = Q_g diag(-1/2, -1/2, 1), by direction")
SEC = np.arange(O.N_REG) % O.N_SEC
INNER = (SEC < 3) | (SEC >= O.N_SEC - 3)                                # primary at |l| < 45 deg
out["plane_by_direction"] = []
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 12)]:
    e = dict(range=[float(O.TH_EDGES[lo]), float(O.TH_EDGES[hi])])
    txt_ = f"  theta {O.TH_EDGES[lo]:3.0f}-{O.TH_EDGES[hi]:3.0f}\":"
    for key, lab, regs in [("all", "all sky", np.ones(O.N_REG, bool)), ("inner", "|l| < 45 deg", INNER), ("elsewhere", "elsewhere", ~INNER)]:
        N, rhs, F = O.unpack(T2[regs][:, lo:hi].reshape(-1, O.NQ).sum(axis=0))
        den = float(PLANE @ F @ PLANE); qg = float(PLANE @ rhs) / den; sg = float(np.sqrt(0.5 / den))
        e[key] = [qg, sg, int(N)]
        txt_ += f"   {lab}: {qg:+.5f} +/- {sg:.5f} ({qg/sg:+.1f} sigma, N = {int(N)})"
    out["plane_by_direction"].append(e)
    print(txt_)

print("binaries of the independent selection (observed values, no chance correction)")
p = np.load(pairfile)
out["binaries"] = []
bfit = {}
for lab, m in [("10-80 kAU", p["sel"] & (p["s"] >= 10000)), ("2-10 kAU", p["sel"] & (p["s"] < 10000))]:
    nm, sh, _ = geometry(p["l1"][m], p["b1"][m], p["l2"][m], p["b2"][m])
    f = quad_fit(nm, sh)
    bfit[lab] = (f["q"], f["cov"])
    out["binaries"].append(describe(lab, int(m.sum()), f["q"], f["cov"], rng))

print("quadrupole of the 10-80 kAU binaries against two one-parameter patterns (chi^2 with 4 degrees of freedom)")
q, cov = bfit["10-80 kAU"]; Ci = np.linalg.inv(cov)
q_close = fits[(0, 2)][0]
out["patterns"] = []
for lab, t in [("alignment with the Galactic plane, Q = Q_zz diag(-1/2, -1/2, 1)", PLANE), ("pattern of the optical pairs with 2\"-8\"", q_close)]:
    a = float(t @ Ci @ q) / float(t @ Ci @ t); sa = float(1.0 / np.sqrt(t @ Ci @ t))
    res = q - a * t
    chi2 = float(res @ Ci @ res); chi0 = float(q @ Ci @ q)
    out["patterns"].append(dict(label=lab, amplitude=[a, sa], chi2=chi2, chi2_zero=chi0, delta_chi2=chi0 - chi2))
    print(f"  {lab:66s} amplitude {a:+.4f} +/- {sa:.4f} ({a/sa:+.1f} sigma);  chi^2 = {chi2:6.2f}  (no quadrupole: {chi0:.2f}; improvement {chi0-chi2:.2f})")
json.dump(out, open(outfile, "w"), indent=1)
