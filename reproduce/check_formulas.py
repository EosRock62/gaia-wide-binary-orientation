"""
Independent numerical check of the formulae of the paper (no catalogue data needed).

Every formula is checked with a random sample (Monte Carlo) or with a direct numerical calculation that does not rely
on the analysis code; where appropriate the analysis code itself (wbpa.py, wbspin.py) is tested in addition on
artificial data with known answer.

Usage: python3 check_formulas.py [code directory] [output.json]
"""
import sys, os, json, math
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
code_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "code")
out_json = sys.argv[2] if len(sys.argv) > 2 else None
sys.path.insert(0, code_dir)
import wbpa, wbspin

rng = np.random.default_rng(314159)
results = []

NS = 5.0     # criterion for random samples: deviation of at most NS standard deviations of the sampling error

def check(name, value, expected, tol, note=""):
    """Deterministic check: |value - expected| <= tolerance."""
    ok = bool(abs(value - expected) <= tol)
    results.append(dict(test=name, value=float(value), expected=float(expected), tolerance=float(tol), ok=ok))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: {value:+.6g}  (expected {expected:+.6g}, tolerance {tol:.2g}) {note}")
    return ok

def check_mc(name, value, expected, sigma, note=""):
    """Check on a random sample: deviation in units of the sampling error sigma, criterion NS."""
    pull = (value - expected) / sigma
    ok = bool(abs(pull) <= NS)
    results.append(dict(test=name, value=float(value), expected=float(expected), sigma=float(sigma), deviation_in_sigma=float(pull), ok=ok))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: {value:+.6g}  (expected {expected:+.6g} ± {sigma:.2g}; deviation {pull:+.1f} sigma) {note}")
    return ok

def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def iso(n):
    return unit(rng.normal(size=(n, 3)))

def tangent_pair(nhat, e):
    """Orthonormal basis of the plane of the sky at nhat: u1 = projected axis e, u2 = nhat x u1."""
    ep = e[None, :] - (nhat @ e)[:, None] * nhat
    sinpsi = np.linalg.norm(ep, axis=1)
    u1 = ep / sinpsi[:, None]
    return u1, np.cross(nhat, u1), sinpsi

def sample_quadrupole(n, A):
    """Directions r with density (1/4pi)(1 + r^T A r), A symmetric and traceless (rejection sampling)."""
    lam = np.max(np.abs(np.linalg.eigvalsh(A)))
    out = np.empty((0, 3))
    while out.shape[0] < n:
        r = iso(2 * n)
        f = 1.0 + np.einsum("ij,jk,ik->i", r, A, r)
        keep = rng.uniform(0, 1 + lam, r.shape[0]) < f
        out = np.vstack([out, r[keep]])
    return out[:n]

def project(r, nhat):
    sp = r - np.sum(r * nhat, axis=1)[:, None] * nhat
    return sp / np.linalg.norm(sp, axis=1)[:, None], np.linalg.norm(sp, axis=1)

# =====================================================================================================
print("\n1  Statistic X: expectation 0 and variance sin^4(psi)/8 for random position angles")
e = unit(np.array([0.3, -0.5, 0.8]))
N = 2_000_000
for psi_deg in (25.0, 60.0, 90.0):
    psi = np.radians(psi_deg)
    # line of sight at a fixed angle psi to the axis, random position angle
    a1 = unit(np.cross(e, [1.0, 0, 0])); a2 = np.cross(e, a1)
    az = rng.uniform(0, 2 * np.pi, N)
    nhat = np.cos(psi) * e[None, :] + np.sin(psi) * (np.cos(az)[:, None] * a1 + np.sin(az)[:, None] * a2)
    u1, u2, sinpsi = tangent_pair(nhat, e)
    phi = rng.uniform(0, 2 * np.pi, N)
    shat = np.cos(phi)[:, None] * u1 + np.sin(phi)[:, None] * u2
    X = (shat @ e) ** 2 - (1 - (nhat @ e) ** 2) / 2          # definition
    Xc, mu_n = wbpa.X_axis(nhat, shat, e)                    # analysis code
    check(f"psi={psi_deg:.0f}: X of the code equals the definition (max. difference)", np.max(np.abs(X - Xc)), 0.0, 1e-12)
    check(f"psi={psi_deg:.0f}: X = (sin^2 psi / 2) cos 2phi (max. difference)", np.max(np.abs(X - 0.5 * np.sin(psi) ** 2 * np.cos(2 * phi))), 0.0, 1e-9)
    var_th = np.sin(psi) ** 4 / 8
    check_mc(f"psi={psi_deg:.0f}: mean of X", X.mean(), 0.0, np.sqrt(var_th / N))
    check(f"psi={psi_deg:.0f}: variance of X", X.var(), var_th, 4 * var_th * np.sqrt(1.0 / N))   # scale of Var(X^2) ~ var^2/2

# =====================================================================================================
print("\n2  Spatial preferred direction -> distribution of position angles (axial symmetry)")
a = 0.30
A = 1.5 * a * (np.outer(e, e) - np.eye(3) / 3)              # r^T A r = a P2(r.e)
N = 3_000_000
r = sample_quadrupole(N, A)
check_mc("sample: <P2(r.e)> = a/5", np.mean(1.5 * (r @ e) ** 2 - 0.5), a / 5, np.sqrt(0.2 / N) * 1.1)
nhat = iso(N)
shat, sproj = project(r, nhat)
X, mu_n = wbpa.X_axis(nhat, shat, e)
check_mc("sky average <X> = a/15", X.mean(), a / 15, np.sqrt((8 / 15) / 8 / N))
sin4 = (1 - mu_n ** 2) ** 2
for lo, hi in ((0.0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 1.0)):
    m = (np.abs(mu_n) >= lo) & (np.abs(mu_n) < hi)
    check_mc(f"|cos psi| in [{lo},{hi}): <X> = (a/8) <sin^4 psi>", X[m].mean(), a / 8 * sin4[m].mean(), np.sqrt(np.mean(sin4[m]) / 8 / m.sum()))
u1, u2, sinpsi = tangent_pair(nhat, e)
c2 = (shat * u1).sum(1) ** 2 - (shat * u2).sum(1) ** 2       # cos 2phi
m = np.abs(mu_n) < 0.2
check_mc("near psi=90 deg: <cos 2phi> = (a/4) <sin^2 psi>", c2[m].mean(), a / 4 * np.mean(sinpsi[m] ** 2), np.sqrt(0.5 / m.sum()))
# fraction "closer to the plane" (|cos phi| < cos 45 deg) at latitude b: 1/2 - (a/2pi) cos^2 b   (axis e = pole)
cphi = np.abs((shat * u1).sum(1))
for lo, hi in ((0.0, 0.2), (0.4, 0.6)):
    m = (np.abs(mu_n) >= lo) & (np.abs(mu_n) < hi)
    check(f"|sin b| in [{lo},{hi}): fraction 'closer to the plane' = 1/2 - (a/2pi)<cos^2 b>", np.mean(cphi[m] < np.cos(np.pi / 4)),
          0.5 - a / (2 * np.pi) * np.mean(sinpsi[m] ** 2), 4 * 0.5 / np.sqrt(m.sum()))
# amplitude estimator (constant template eps0): A_hat = Sum eps0 X / Sum eps0^2 h,  h = (15/8) sin^4 psi
eps0 = 0.016
h = 15.0 / 8.0 * sin4
A_hat = np.sum(eps0 * X) / np.sum(eps0 ** 2 * h)
sig_A = np.sqrt(np.sum(eps0 ** 2 * sin4 / 8)) / np.sum(eps0 ** 2 * h)
check_mc("amplitude estimator: A = (a/15)/eps0", A_hat, (a / 15) / eps0, sig_A)
check("error formula of the amplitude = sqrt((8/225)/Sum eps0^2 sin^4 psi)", sig_A, np.sqrt((8 / 225) / np.sum(eps0 ** 2 * sin4)), 1e-12)

# =====================================================================================================
print("\n3  General quadrupole: fitted tensor Q = A/6 (analysis code quad_fit)")
B = rng.normal(size=(3, 3)); B = 0.5 * (B + B.T); B -= np.trace(B) / 3 * np.eye(3)
B *= 0.35 / np.max(np.abs(np.linalg.eigvalsh(B)))
N = 3_000_000
r = sample_quadrupole(N, B)
nhat = iso(N)
shat, sproj = project(r, nhat)
qf = wbpa.quad_fit(nhat, shat)
sig = np.sqrt(np.diag(qf["cov"]))
names = ["Q_xx", "Q_yy", "Q_xy", "Q_xz", "Q_yz"]; target = [B[0, 0] / 6, B[1, 1] / 6, B[0, 1] / 6, B[0, 2] / 6, B[1, 2] / 6]
for k in range(5):
    check_mc(f"{names[k]} = A/6", qf["q"][k], target[k], sig[k])
# independence of the sky distribution: lines of sight strongly concentrated towards the plane
bb = np.radians(rng.normal(0, 12, N)); ll = rng.uniform(0, 2 * np.pi, N)
nhat2 = np.column_stack([np.cos(bb) * np.cos(ll), np.cos(bb) * np.sin(ll), np.sin(bb)])
shat2, _ = project(r, nhat2)
qf2 = wbpa.quad_fit(nhat2, shat2); sig2 = np.sqrt(np.diag(qf2["cov"]))
for k in range(5):
    check_mc(f"{names[k]} = A/6 for a non-uniform sky distribution", qf2["q"][k], target[k], sig2[k])
# How does the conversion depend on the separation distribution?  dN/dr ~ r^-gamma, selection in a range of projected
# separation:  Q = (rho/4) A  with  rho = (gamma+1)/(gamma+2);  gamma = 1 (Oepik) gives Q = A/6.
B2 = B * (0.12 / 0.35)                                        # for gamma != 1 the relation holds to first order in A
for gamma in (1.0, 1.6, 3.0):
    Nn = 3_000_000
    rr = sample_quadrupole(Nn, B2)
    uu = rng.uniform(0, 1, Nn)
    r_lo, r_hi = 0.5, 500.0                                   # r < 0.5 can never be projected into the selected range
    if gamma == 1.0:
        rad = r_lo * (r_hi / r_lo) ** uu                      # uniform in the logarithm
    else:
        lo_, hi_ = r_lo ** (1 - gamma), r_hi ** (1 - gamma)
        rad = (lo_ + uu * (hi_ - lo_)) ** (1 / (1 - gamma))
    nh = iso(Nn)
    sh, sp = project(rr, nh)
    sel = (sp * rad > 0.5) & (sp * rad < 2.0)                 # range of projected separation, far from the edges
    q_ = wbpa.quad_fit(nh[sel], sh[sel]); s_ = np.sqrt(np.diag(q_["cov"]))
    rho = (gamma + 1) / (gamma + 2)
    Bv = np.array([B2[0, 0], B2[1, 1], B2[0, 1], B2[0, 2], B2[1, 2]])
    chi2 = np.sum(((q_["q"] - rho / 4 * Bv) / s_) ** 2)
    check(f"separation distribution r^-{gamma}: Q = (rho/4) A with rho = {rho:.4f} (chi2 for 5 degrees of freedom, bound 30; {int(sel.sum())} pairs)", chi2, 5.0, 25.0)
    if gamma == 3.0:
        chi2_6 = np.sum(((q_["q"] - Bv / 6) / s_) ** 2)
        ok = chi2_6 > 40
        results.append(dict(test="discriminating power: r^-3 is incompatible with Q = A/6", value=float(chi2_6), expected=40.0, tolerance=0.0, ok=bool(ok)))
        print(f"  [{'OK ' if ok else 'FAIL'}] discriminating power of the check: for r^-3, Q = A/6 is excluded (chi2 = {chi2_6:.0f} > 40)")

# =====================================================================================================
print("\n4  Error formula of the quadrupole fit (covariance = F^-1 / 2) with random position angles")
N = 40_000
bb = np.radians(rng.normal(0, 20, N)); ll = rng.uniform(0, 2 * np.pi, N)
nhat = np.column_stack([np.cos(bb) * np.cos(ll), np.cos(bb) * np.sin(ll), np.sin(bb)])
e_n, e_e = wbpa.tangent_basis(nhat)
vals = []
for it in range(400):
    ph = rng.uniform(0, 2 * np.pi, N)
    q_ = wbpa.quad_fit(nhat, np.cos(ph)[:, None] * e_n + np.sin(ph)[:, None] * e_e)
    vals.append([-(q_["q"][0] + q_["q"][1]), q_["q"][0] - q_["q"][1]])
vals = np.array(vals); C = q_["cov"]
bz = np.array([-1, -1, 0, 0, 0.0]); bd = np.array([1, -1, 0, 0, 0.0])
check_mc("scatter of Q_zz / formal error", vals[:, 0].std(ddof=1) / np.sqrt(bz @ C @ bz), 1.0, 1 / np.sqrt(2 * 400))
check_mc("scatter of Q_xx-Q_yy / formal error", vals[:, 1].std(ddof=1) / np.sqrt(bd @ C @ bd), 1.0, 1 / np.sqrt(2 * 400))
check_mc("mean of Q_zz for random angles", vals[:, 0].mean(), 0.0, np.sqrt(bz @ C @ bz) / np.sqrt(400))

# =====================================================================================================
print("\n5  Sense of rotation: E[sigma | n] = (d/2)(n.e) and estimator d = 2 Sum sigma c / Sum c^2")
d_true = 0.4
N = 3_000_000
L = iso(3 * N); keep = rng.uniform(0, 1 + d_true, L.shape[0]) < 1 + d_true * (L @ e); L = L[keep][:N]
nhat = iso(L.shape[0])
sigma = np.sign(np.sum(L * nhat, axis=1))
d_hat, d_err = wbspin.spin_dipole(nhat, sigma, e)
check_mc("dipole estimator", d_hat, d_true, d_err)
check("error formula 2/sqrt(Sum c^2)", d_err, 2 / np.sqrt(np.sum((nhat @ e) ** 2)), 1e-12)
nh = iso(1_000_000)
d_all, _ = wbspin.spin_dipole(nh, np.sign(nh[:, 2]), (0, 0, 1))
check("all angular momenta parallel to the axis: d = 3", d_all, 3.0, 0.01)

# =====================================================================================================
print("\n6  Orbital planes: phase average of sin^2(gamma) for circular orbits = 2|cos i|/(1+cos^2 i)")
for ci in (0.2, 0.6, 0.95):
    ph = rng.uniform(0, 2 * np.pi, 2_000_000)
    sx, sy = np.cos(ph), np.sin(ph) * ci; vx, vy = -np.sin(ph), np.cos(ph) * ci
    s2g = (sx * vy - sy * vx) ** 2 / ((sx ** 2 + sy ** 2) * (vx ** 2 + vy ** 2))
    check_mc(f"cos i = {ci}", s2g.mean(), 2 * ci / (1 + ci * ci), s2g.std() / np.sqrt(ph.size))
mu = np.linspace(0, 1, 2_000_001)
f = 2 * mu / (1 + mu * mu)
check("average over random orbit orientations = ln 2", np.trapezoid(f, mu), math.log(2), 1e-9)
check("coupling to P2: integral f(mu) P2(mu) dmu = 3/2 - 2 ln 2", np.trapezoid(f * (1.5 * mu * mu - 0.5), mu), 1.5 - 2 * math.log(2), 1e-9)
# toy model of the supplementary plan: orbit normals ~ 1 + kappa P2(L.z), circular orbits
kappa = 0.2; N = 4_000_000
L = iso(3 * N); keep = rng.uniform(0, 1 + kappa, L.shape[0]) < 1 + kappa * (1.5 * L[:, 2] ** 2 - 0.5); L = L[keep][:N]
t1 = unit(np.cross(L, rng.normal(size=L.shape))); t2 = np.cross(L, t1)
ph = rng.uniform(0, 2 * np.pi, L.shape[0])
r = np.cos(ph)[:, None] * t1 + np.sin(ph)[:, None] * t2; vv = -np.sin(ph)[:, None] * t1 + np.cos(ph)[:, None] * t2
nhat = iso(L.shape[0])
shat, _ = project(r, nhat)
qf = wbpa.quad_fit(nhat, shat); qzz = -(qf["q"][0] + qf["q"][1]); qerr = np.sqrt(bz @ qf["cov"] @ bz)
check_mc("toy model kappa=0.2: Q_zz = -kappa/12", qzz, -kappa / 12, qerr)
vp = vv - np.sum(vv * nhat, axis=1)[:, None] * nhat
that = np.cross(nhat, shat)
vperp = np.sum(vp * that, axis=1); vpar = np.sum(vp * shat, axis=1)
slope, serr = wbspin.gamma_latitude_slope(nhat, vperp ** 2 / (vperp ** 2 + vpar ** 2))
check_mc("toy model kappa=0.2: slope of sin^2(gamma) against P2(sin b) = kappa (3/2 - 2 ln 2)", slope, kappa * (1.5 - 2 * math.log(2)), serr)

# the same with 40 independent smaller samples: the deviations must scatter like a normal distribution
pq, ps = [], []
for it in range(40):
    Nn = 500_000
    L = iso(3 * Nn); keep = rng.uniform(0, 1 + kappa, L.shape[0]) < 1 + kappa * (1.5 * L[:, 2] ** 2 - 0.5); L = L[keep][:Nn]
    t1 = unit(np.cross(L, rng.normal(size=L.shape))); t2 = np.cross(L, t1)
    ph = rng.uniform(0, 2 * np.pi, L.shape[0])
    r = np.cos(ph)[:, None] * t1 + np.sin(ph)[:, None] * t2; vv = -np.sin(ph)[:, None] * t1 + np.cos(ph)[:, None] * t2
    nhat = iso(L.shape[0]); shat, _ = project(r, nhat)
    qf = wbpa.quad_fit(nhat, shat)
    pq.append((-(qf["q"][0] + qf["q"][1]) + kappa / 12) / np.sqrt(bz @ qf["cov"] @ bz))
    vp = vv - np.sum(vv * nhat, axis=1)[:, None] * nhat; that = np.cross(nhat, shat)
    vperp = np.sum(vp * that, axis=1); vpar = np.sum(vp * shat, axis=1)
    sl, se = wbspin.gamma_latitude_slope(nhat, vperp ** 2 / (vperp ** 2 + vpar ** 2))
    ps.append((sl - kappa * (1.5 - 2 * math.log(2))) / se)
pq, ps = np.array(pq), np.array(ps)
check_mc("40 samples, Q_zz: mean deviation in standard errors", pq.mean(), 0.0, 1 / np.sqrt(40))
check_mc("40 samples, Q_zz: scatter of the deviations (expected 1)", pq.std(ddof=1), 1.0, 1 / np.sqrt(2 * 39))
check_mc("40 samples, slope: mean deviation in standard errors", ps.mean(), 0.0, 1 / np.sqrt(40))
check_mc("40 samples, slope: scatter of the deviations (expected 1)", ps.std(ddof=1), 1.0, 1 / np.sqrt(2 * 39))

# =====================================================================================================
print("\n7  MOND field: parameters of the external field and asymptotic potential")
g_e = 1.785
nu = lambda y: 0.5 + np.sqrt(0.25 + 1.0 / y)
lo, hi = 1e-6, g_e
for _ in range(200):
    mid = 0.5 * (lo + hi)
    lo, hi = (lo, mid) if nu(mid) * mid > g_e else (mid, hi)
gNe = 0.5 * (lo + hi); nu_e = nu(gNe)
K_e = (math.log(nu(gNe * 1.0001)) - math.log(nu(gNe / 1.0001))) / (2 * math.log(1.0001))      # d ln nu / d ln y, numerically
# closed expressions for the simple interpolating function: g_Ne = g_e^2/(1+g_e), nu_e = (1+g_e)/g_e, K_e = -1/(2+g_e)
check("g_Ne from nu(g_Ne) g_Ne = g_e (bisection) against g_e^2/(1+g_e)", gNe, g_e ** 2 / (1 + g_e), 1e-10)
check("g_Ne (value quoted in the paper)", gNe, 1.14407, 1e-5)
check("nu_e against (1+g_e)/g_e", nu_e, (1 + g_e) / g_e, 1e-10)
check("nu_e (value quoted in the paper)", nu_e, 1.56022, 1e-5)
check("K_e = d ln nu / d ln y (numerical derivative) against -1/(2+g_e)", K_e, -1 / (2 + g_e), 1e-7)
check("K_e (value quoted in the paper)", K_e, -0.26420, 1e-5)
check("angle-averaged boost nu_e (1 + K_e/3)", nu_e * (1 + K_e / 3), 1.42282, 1e-5)
check("potential depth equator/axis = 1 + K_e/2", 1 + K_e / 2, 0.86790, 1e-5)
# the asymptotic potential Phi = -(nu_e/r)(1 + (K_e/2) sin^2 theta) satisfies the linearised field equation:
# Laplace(Phi) = div[ nu_e g_N1 + nu_e K_e (g_N1.z) z ]  outside the mass, with g_N1 = -r/r^3
def phi_as(p):
    x, y, z = p; rr = math.sqrt(x * x + y * y + z * z)
    return -(nu_e / rr) * (1 + 0.5 * K_e * (x * x + y * y) / (rr * rr))
def lap(fun, p, hh=1e-3):
    s = -6 * fun(p)
    for k in range(3):
        for sg in (-1, 1):
            q = list(p); q[k] += sg * hh; s += fun(q)
    return s / hh ** 2
def rhs(p, hh=1e-3):
    # divergence of the vector field  F = nu_e * gN1 + nu_e K_e (gN1_z) z^
    def F(q):
        x, y, z = q; r3 = (x * x + y * y + z * z) ** 1.5
        return np.array([-nu_e * x / r3, -nu_e * y / r3, -nu_e * (1 + K_e) * z / r3])
    s = 0.0
    for k in range(3):
        qp = list(p); qm = list(p); qp[k] += hh; qm[k] -= hh
        s += (F(qp)[k] - F(qm)[k]) / (2 * hh)
    return -s                                                 # Laplace(Phi) = -div g
for p in ([1.3, 0.4, 0.9], [0.2, -1.1, 2.0], [2.5, 0.3, 0.1]):
    check(f"linearised field equation at r = {p}", lap(phi_as, p), rhs(p), 2e-5)
# units
G = 6.67430e-11; Msun = 1.98841e30; AU = 1.495978707e11; pc = 3.0856775814913673e16; yr = 3.15576e7; a0 = 1.2e-10
rM1 = math.sqrt(G * Msun / a0) / AU
check("MOND radius for 1 solar mass [AU]", rM1, 7029.0, 2.0)
M = 1.2
rM = math.sqrt(G * M * Msun / a0); vM = (G * M * Msun * a0) ** 0.25; tM = rM / vM
check("r_M for 1.2 solar masses [pc]", rM / pc, 0.03733, 2e-5)
check("v_M for 1.2 solar masses [km/s]", vM / 1e3, 0.3718, 1e-4)
check("t_M for 1.2 solar masses [yr]", tM / yr, 9.817e4, 30.0)
check("mass belonging to t_M = 1.0e5 yr [solar masses]", 1.2 * (1.0e5 * yr / tM) ** 4, 1.29, 0.01)
check("circular velocity for 1 solar mass at 1 AU [km/s]", math.sqrt(G * Msun / AU) / 1e3, 29.7847, 0.002)
check("conversion 1 mas/yr at 1 kpc [km/s]", AU / yr / 1e3, 4.74047, 1e-4)

# =====================================================================================================
print("\n8  Newtonian orbits: median of the scaled velocity (independent of the orbit integrator)")
N = 2_000_000
ecc = 0.98 * np.sqrt(rng.uniform(0, 1, N))                     # thermal distribution, truncated at 0.98 as in the simulations
Mm = rng.uniform(0, 2 * np.pi, N); E = Mm.copy()
for _ in range(100):
    E = E - (E - ecc * np.sin(E) - Mm) / (1 - ecc * np.cos(E))
xo = np.cos(E) - ecc; yo = np.sqrt(1 - ecc ** 2) * np.sin(E)   # a = 1, GM = 1
fac = 1 / (1 - ecc * np.cos(E)); vxo = -fac * np.sin(E); vyo = fac * np.sqrt(1 - ecc ** 2) * np.cos(E)
p_ = iso(N); q_ = unit(np.cross(p_, rng.normal(size=(N, 3))))
R3 = xo[:, None] * p_ + yo[:, None] * q_; V3 = vxo[:, None] * p_ + vyo[:, None] * q_
los = iso(N)
sp = R3 - np.sum(R3 * los, axis=1)[:, None] * los; vp = V3 - np.sum(V3 * los, axis=1)[:, None] * los
vt = np.linalg.norm(vp, axis=1) * np.sqrt(np.linalg.norm(sp, axis=1))
check("median of v_p / sqrt(GM/s), Kepler orbits", np.median(vt), 0.555, 0.004, "(simulation A_newton: 0.555)")

# =====================================================================================================
print("\n9  Galactic tidal field and impulse approximation")
# potential of the Milky Way: flat rotation curve plus harmonic oscillation perpendicular to the plane
vc = 1.0; R0 = 1.0; Om = vc / R0; nuz = 2.6 * Om
def acc(p):
    x, y, z = p; R2 = x * x + y * y
    return np.array([-vc ** 2 * x / R2, -vc ** 2 * y / R2, -nuz ** 2 * z])
p0 = np.array([-R0, 0.0, 0.0])                                 # position of the binary; Galactic centre at the origin
ghat = np.array([1.0, 0.0, 0.0]); zhat = np.array([0, 0, 1.0]); that = np.cross(zhat, ghat)
for dr in (np.array([1e-4, 0, 0]), np.array([0, 1e-4, 0]), np.array([0, 0, 1e-4]), np.array([6e-5, -3e-5, 5e-5])):
    num = acc(p0 + dr) - acc(p0)
    th = Om ** 2 * ((dr @ ghat) * ghat - (dr @ that) * that) - nuz ** 2 * dr[2] * zhat
    check(f"tidal acceleration for dr = {dr / 1e-4}", np.linalg.norm(num - th) / np.linalg.norm(th), 0.0, 5e-4)
Gc = 4.30091e-3 * (1.0227) ** 2                                # G in pc^3 / (Msun Myr^2)
check("density belonging to the vertical period of 84 Myr: (2 pi/T)^2 / (4 pi G) [Msun/pc^3]", (2 * np.pi / 84.0) ** 2 / (4 * np.pi * Gc), 0.099, 0.003)
# impulse of a straight-line fly-by on a star at rest: dv = 2 G m / (V b), towards the point of closest approach
m_p, V, b = 0.7, 3.0, 0.8
t = np.linspace(-4000, 4000, 4_000_001)
ax_ = m_p * b / (b * b + (V * t) ** 2) ** 1.5; ay_ = m_p * V * t / (b * b + (V * t) ** 2) ** 1.5
check("impulse perpendicular to the path", np.trapezoid(ax_, t), 2 * m_p / (V * b), 1e-6)
check("impulse along the path", np.trapezoid(ay_, t), 0.0, 1e-9)
sig = np.array([35.0, 22.0, 17.0]) * np.sqrt(2)
check("relative velocities: sqrt(2) * (35, 22, 17) km/s -> first component", sig[0], 49.5, 0.01)
vvv = rng.normal(size=(2_000_000, 3)) * np.array([49.5, 31.1, 24.0])
check("mean relative velocity [km/s]", np.linalg.norm(vvv, axis=1).mean(), 57.2, 0.15)

# =====================================================================================================
print("\n10  Two-body source term, null points, molecular clouds")
# identity used for the source of the two-body solver: for a divergence-free field g,
#   div[ nu(|g|) g ] = nu'(y) g_a g_b d_a g_b / y,   y = |g|;
# checked with the Newtonian field of two masses plus a uniform external field
m1, m2 = 0.35, 0.65; x1 = np.array([-0.4, 0.1, 0.0]); x2 = np.array([0.5, -0.2, 0.3]); gext = np.array([0.0, 0.0, gNe])
def g_newton(p):
    d1 = p - x1; d2 = p - x2
    return gext - m1 * d1 / np.linalg.norm(d1) ** 3 - m2 * d2 / np.linalg.norm(d2) ** 3
def grad_g_newton(p):                                           # out[a, b] = d_a g_b = sum_k m_k (3 r_a r_b / r^5 - delta_ab / r^3)
    out = np.zeros((3, 3))
    for mk, xk in ((m1, x1), (m2, x2)):
        d = p - xk; rk = np.linalg.norm(d)
        out += mk * (3 * np.outer(d, d) / rk ** 5 - np.eye(3) / rk ** 3)
    return out
dnu = lambda y: -0.5 / (y * y * np.sqrt(0.25 + 1.0 / y))        # derivative of nu(y) = 1/2 + sqrt(1/4 + 1/y)
check("derivative of nu (numerical against closed form)", (nu(0.8 + 1e-6) - nu(0.8 - 1e-6)) / 2e-6, dnu(0.8), 1e-8)
for p in (np.array([0.9, 0.7, -0.5]), np.array([-1.2, 0.3, 0.8]), np.array([0.1, -0.9, 1.5])):
    hh = 1e-4; div = 0.0; gnum = np.zeros((3, 3))
    for k in range(3):
        qp = p.copy(); qm = p.copy(); qp[k] += hh; qm[k] -= hh
        gp, gm = g_newton(qp), g_newton(qm)
        div += (nu(np.linalg.norm(gp)) * gp[k] - nu(np.linalg.norm(gm)) * gm[k]) / (2 * hh)
        gnum[k] = (gp - gm) / (2 * hh)
    g0 = g_newton(p); y0 = np.linalg.norm(g0)
    check(f"gradient of the Newtonian field of two masses at {p} (max. difference)", np.max(np.abs(gnum - grad_g_newton(p))), 0.0, 1e-6)
    check(f"div[nu(|g|) g] = nu' g_a g_b d_a g_b / |g| at {p}", div, dnu(y0) * (g0 @ grad_g_newton(p) @ g0) / y0, 1e-6)
# the same expression for an isolated mass m at distance r: g_a g_b d_a g_b / y = 2 m^2 / r^5
mk, rv = 0.5, np.array([0.3, -0.2, 0.6]); rk = np.linalg.norm(rv)
gk = -mk * rv / rk ** 3; Gk = mk * (3 * np.outer(rv, rv) / rk ** 5 - np.eye(3) / rk ** 3)
check("isolated mass: g_a g_b d_a g_b / |g| = 2 m^2 / r^5", (gk @ Gk @ gk) / np.linalg.norm(gk), 2 * mk ** 2 / rk ** 5, 1e-10)
# null points of the Newtonian field on the axis (external field equals the field of the mass)
check("null point for a unit mass [r_M]", 1 / math.sqrt(gNe), 0.935, 1e-3)
check("null point for each of two half masses [r_M]", math.sqrt(0.5 / gNe), 0.661, 1e-3)
# tidal acceleration of a Plummer sphere on the separation vector r of a binary:
#   a = -G M_c [ r / D^3 - 3 R (R.r) / D^5 ],  D^2 = |R|^2 + a_c^2,  R = position of the cloud relative to the binary
Mc, ac = 2.3, 0.7; Rv = np.array([1.1, -0.6, 0.4])
def plummer_acc(p):                                             # p = position relative to the centre of the cloud
    return -Mc * p / (p @ p + ac * ac) ** 1.5
for dr in (np.array([1e-4, 0, 0]), np.array([0, 1e-4, 0]), np.array([3e-5, -5e-5, 8e-5])):
    numd = plummer_acc(-Rv + dr / 2) - plummer_acc(-Rv - dr / 2)
    D2 = Rv @ Rv + ac * ac
    th = -Mc * (dr / D2 ** 1.5 - 3 * Rv * (Rv @ dr) / D2 ** 2.5)
    check(f"tidal acceleration of a Plummer sphere for dr = {dr / 1e-4}", np.linalg.norm(numd - th) / np.linalg.norm(th), 0.0, 1e-6)
# parameters of the cloud model
check("scale height of a Gaussian layer: Sigma / (sqrt(2 pi) rho_0) for 1.7 Msun/pc^2 and 0.0104 Msun/pc^3 [pc]", 1.7 / (math.sqrt(2 * math.pi) * 0.0104), 65.2, 0.3)
check("mean surface density within the projected half-mass radius of a Plummer sphere, 3e5 Msun, a_c = 18 pc [Msun/pc^2]", 0.5 * 3e5 / (math.pi * 18.0 ** 2), 147.0, 1.0)
check("the same for 1e6 Msun, a_c = 33 pc [Msun/pc^2]", 0.5 * 1e6 / (math.pi * 33.0 ** 2), 146.0, 1.0)
kms_in_pc_per_myr = 1e3 * 3.15576e13 / pc
check("median vertical amplitude (sigma_z / nu_z) sqrt(2 ln 2) for sigma_z = 24/sqrt(2) km/s and a period of 84 Myr [pc]",
      24.0 / math.sqrt(2) * kms_in_pc_per_myr / (2 * math.pi / 84.0) * math.sqrt(2 * math.log(2)), 273.0, 2.0)
for a_au, p_myr in ((1e4, 0.91), (8e4, 20.7)):
    check(f"orbital period at a = {a_au:.0f} AU for 1.2 solar masses [Myr]", math.sqrt(a_au ** 3 / 1.2) / 1e6, p_myr, 0.02 * p_myr)
check("ratio of the mean density of molecular gas to the density of the vertical tide", 0.0104 / ((2 * np.pi / 84.0) ** 2 / (4 * np.pi * Gc)), 0.105, 0.005)

# =====================================================================================================
n_bad = sum(1 for r in results if not r["ok"])
pulls = np.array([r["deviation_in_sigma"] for r in results if "deviation_in_sigma" in r])
print(f"\nrandom-sample checks: {pulls.size}; deviations in standard errors: mean {pulls.mean():+.2f}, scatter {pulls.std(ddof=1):.2f}, largest {np.abs(pulls).max():.2f}")
print(f"TOTAL: {len(results)} checks, of which {len(results) - n_bad} passed and {n_bad} failed")
if out_json:
    json.dump(results, open(out_json, "w"), indent=1)
sys.exit(0 if n_bad == 0 else 1)
