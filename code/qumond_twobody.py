"""
Second, independent QUMOND calculation: two point masses in a homogeneous external field, solved in three dimensions
with a spherical-harmonic expansion about the centre of mass.

Units: G*M_tot = 1, a0 = 1 (lengths in r_M).  External Newtonian field g_Ne along +z.
Masses m1, m2 (m1 + m2 = 1) at x1 = -m2 d n, x2 = +m1 d n with n = (sin alpha, 0, cos alpha).

Field equation: g = nu_e g_Ne z + g_int, g_int = -grad Phi_int, Laplace(Phi_int) = -div( nu(|g_N|) g_N ).
Decomposition (different from qumond_field.py): Phi_int = sum_i Phi_i^iso + Phi_res, where
g_i^iso = nu(m_i/r_i^2) (-m_i r_i/r_i^3) is the exact QUMOND field of the isolated mass i.  The residual source

    q_res = -[ div(nu(|g_N|) g_N) - sum_i div(nu(|g_i|) g_i) ],     Laplace(Phi_res) = q_res

is finite and smooth at the masses and is evaluated analytically, using div(nu(y) g) = nu'(y) g_a g_b d_a g_b / y for a
divergence-free field g.  Phi_res is obtained from the multipole Green's function on a logarithmic radial grid.

The relative acceleration of the two masses is
    a_rel = a_2 - a_1 = -[nu(m1/d^2) m1 + nu(m2/d^2) m2] n/d^2 - grad Phi_res(x2) + grad Phi_res(x1),
written as a_rel.n = -R/d^2 and a_rel.t = T sin(alpha)/d^2 with t = (cos alpha, 0, -sin alpha), the same convention
as the tables of qumond_field.py.  The orbit integrations use the single-mass tables with the odd part scaled by
f_q = (m1 - m2)/(m1 + m2); this script measures the accuracy of that approximation.
"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline, RegularGridInterpolator
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from qumond_field import NU, solve_gNe


def theta_lm(lmax, mu):
    """Orthonormal associated Legendre functions Theta[l, m, k] (Y_lm = Theta_lm exp(i m phi) is normalised on the sphere)."""
    mu = np.atleast_1d(mu); s = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    Th = np.zeros((lmax + 1, lmax + 1, mu.size))
    Th[0, 0] = np.sqrt(1.0 / (4.0 * np.pi))
    for m in range(1, lmax + 1):
        Th[m, m] = -np.sqrt((2 * m + 1.0) / (2 * m)) * s * Th[m - 1, m - 1]
    for m in range(0, lmax):
        Th[m + 1, m] = np.sqrt(2 * m + 3.0) * mu * Th[m, m]
        for l in range(m + 2, lmax + 1):
            Th[l, m] = np.sqrt((4.0 * l * l - 1.0) / (l * l - m * m)) * (mu * Th[l - 1, m] - np.sqrt(((l - 1.0) ** 2 - m * m) / (4.0 * (l - 1.0) ** 2 - 1.0)) * Th[l - 2, m])
    return Th


class TwoBody:
    def __init__(self, d, alpha_deg, m1=0.5, g_e=1.785, func="simple", lmax=40, n_mu=160, n_phi=80, n_r=2400, rmin=1e-3, rmax=1e4):
        self.nu, self.dnu = NU[func]
        self.gNe = solve_gNe(g_e, self.nu); self.nu_e = self.nu(self.gNe); self.K_e = self.gNe * self.dnu(self.gNe) / self.nu_e
        self.d, self.alpha, self.m = d, np.radians(alpha_deg), (m1, 1.0 - m1)
        n = np.array([np.sin(self.alpha), 0.0, np.cos(self.alpha)]); self.n = n
        self.pos = (-(1.0 - m1) * d * n, m1 * d * n)
        self.lmax = lmax
        mu, w = leggauss(n_mu)
        phi = np.pi * (np.arange(n_phi) + 0.5) / n_phi                      # half range; the source is even in phi
        u = np.linspace(np.log(rmin), np.log(rmax), n_r); r = np.exp(u); du = u[1] - u[0]
        Th = theta_lm(lmax, mu)
        lm = [(l, m) for m in range(lmax + 1) for l in range(m, lmax + 1)]
        self.lm = lm; ls = np.array([l for l, m in lm]); ms = np.array([m for l, m in lm])
        cosm = np.cos(np.outer(np.arange(lmax + 1), phi))                    # (m, n_phi)
        # projection matrix: q(mu_j, phi_k) -> q_lm
        norm = np.where(ms > 0, np.sqrt(2.0), 1.0)
        Wmu = np.stack([Th[l, m] * w for l, m in lm]) * norm[:, None]         # (n_lm, n_mu)
        st = np.sqrt(1.0 - mu * mu)
        ux = st[:, None] * np.cos(phi)[None, :]; uy = st[:, None] * np.sin(phi)[None, :]; uz = mu[:, None] * np.ones_like(phi)[None, :]
        ql = np.empty((n_r, len(lm)))
        for i in range(n_r):
            q = self.q_res(r[i] * ux, r[i] * uy, r[i] * uz)                   # (n_mu, n_phi)
            cm = (2.0 * np.pi / n_phi) * q @ cosm.T                           # (n_mu, m)
            ql[i] = np.einsum("aj,ja->a", Wmu, cm[:, ms])
        f = ql * (r ** 2)[:, None]
        ratio = np.exp(-du)
        Al = np.zeros_like(ql); Bl = np.zeros_like(ql)
        w1 = ratio ** (ls + 1); w0 = ratio ** ls
        for i in range(n_r - 1):
            Al[i + 1] = Al[i] * w1 + 0.5 * du * (f[i] * w1 + f[i + 1])
        # outer contribution: asymptotic source q = -2 nu_e K_e P_2(mu)/r^3  (l = 2, m = 0)
        i20 = lm.index((2, 0))
        Bl[-1, i20] = (-2.0 * self.nu_e * self.K_e * np.sqrt(4.0 * np.pi / 5.0)) / (3.0 * r[-1])
        for i in range(n_r - 2, -1, -1):
            Bl[i] = Bl[i + 1] * w0 + 0.5 * du * (f[i] + f[i + 1] * w0)
        # l = 0: the part of B_0 from beyond r_max is an additive constant of the potential and is dropped
        self.u = u
        self.Phi = CubicSpline(u, -(Al + Bl) / (2 * ls + 1)[None, :], axis=0)
        self.ls, self.ms, self.norm = ls, ms, norm

    def q_res(self, X, Y, Z):
        gx = np.zeros_like(X); gy = np.zeros_like(X); gz = np.full_like(X, self.gNe)
        geo = []
        for mi, xi in zip(self.m, self.pos):
            if mi == 0.0:
                continue
            dx = X - xi[0]; dy = Y - xi[1]; dz = Z - xi[2]
            r2 = dx * dx + dy * dy + dz * dz; r1 = np.sqrt(r2)
            gx -= mi * dx / (r2 * r1); gy -= mi * dy / (r2 * r1); gz -= mi * dz / (r2 * r1)
            geo.append((mi, dx, dy, dz, r2, r1))
        y2 = gx * gx + gy * gy + gz * gz; y = np.sqrt(np.maximum(y2, 1e-300))
        acc = np.zeros_like(X); iso = np.zeros_like(X)
        for mi, dx, dy, dz, r2, r1 in geo:
            gd = gx * dx + gy * dy + gz * dz
            acc += mi * (-y2 / (r2 * r1) + 3.0 * gd * gd / (r2 * r2 * r1))
            iso += self.dnu(mi / r2) * 2.0 * mi * mi / (r2 * r2 * r1)
        return -(self.dnu(y) * acc / y - iso)

    def phi_res(self, x):
        x = np.atleast_2d(x)
        r = np.linalg.norm(x, axis=1); mu = x[:, 2] / r; ph = np.arctan2(x[:, 1], x[:, 0])
        Th = theta_lm(self.lmax, mu)
        out = np.empty(x.shape[0])
        for k in range(x.shape[0]):
            Y = Th[self.ls, self.ms, k] * self.norm * np.cos(self.ms * ph[k])
            out[k] = self.Phi(np.log(r[k])) @ Y
        return out

    def grad_res(self, x, h=None):
        h = h or 2e-4 * max(np.linalg.norm(x), 1e-2)
        g = np.zeros(3)
        for a in (0, 2):                                                     # y-component vanishes by symmetry in the x-z plane
            e = np.zeros(3); e[a] = h
            p = self.phi_res(np.array([x + e, x - e, x + 2 * e, x - 2 * e]))
            g[a] = (8.0 * (p[0] - p[1]) - (p[2] - p[3])) / (12.0 * h)
        return g

    def relative(self):
        """Returns (R, T): a_rel.n = -R/d^2, a_rel.t = T sin(alpha)/d^2."""
        m1, m2 = self.m; d = self.d
        a = -(self.nu(m1 / d ** 2) * m1 + (self.nu(m2 / d ** 2) * m2 if m2 > 0 else 0.0)) * self.n / d ** 2
        a = a - self.grad_res(self.pos[1]) + (self.grad_res(self.pos[0]) if m2 > 0 and m1 > 0 else 0.0)
        t = np.array([np.cos(self.alpha), 0.0, -np.sin(self.alpha)])
        R = -(a @ self.n) * d ** 2
        sa = np.sin(self.alpha)
        T = (a @ t) * d ** 2 / sa if abs(sa) > 1e-9 else 0.0
        return R, T

    def single_mass_field(self, r, mu):
        """For m1 = 1 (mass at the origin): R and T of the internal field at (r, mu), convention of qumond_field.py."""
        x = np.array([r * np.sqrt(1 - mu * mu), 0.0, r * mu])
        g = -self.grad_res(x)
        rh = x / r; th = np.array([mu, 0.0, -np.sqrt(1 - mu * mu)])
        R = self.nu(1.0 / r ** 2) - (g @ rh) * r ** 2
        T = (g @ th) * r ** 2 / np.sqrt(1 - mu * mu)
        return R, T


def table_interp(func, f_q):
    d = np.load(_WBO + f"/out/field_{func}.npz")
    u, mu, R, T = d["u"], d["mu"], d["R"], d["T"]
    Rm, Tm = R[:, ::-1], T[:, ::-1]
    R_q = 0.5 * (R + Rm) + f_q * 0.5 * (R - Rm); T_q = 0.5 * (T - Tm) + f_q * 0.5 * (T + Tm)
    return RegularGridInterpolator((u, mu), R_q), RegularGridInterpolator((u, mu), T_q)


def resolution(d):
    """Angular resolution needed for a given separation (the masses sit at r = d/2 from the expansion centre)."""
    if d <= 1.0:
        return dict(lmax=40, n_mu=160, n_phi=80, n_r=1200)
    if d <= 2.0:
        return dict(lmax=64, n_mu=256, n_phi=128, n_r=1200)
    return dict(lmax=96, n_mu=384, n_phi=192, n_r=1200)


D_GRID = np.exp(np.linspace(np.log(0.15), np.log(4.0), 36))
A_GRID = np.array([3.0, 10.0, 17.5, 25.0, 32.5, 40.0, 47.5, 55.0, 62.5, 70.0, 77.5, 85.0, 90.0])


def _one(args):
    d, al, m1, func = args
    tb = TwoBody(d, al, m1=m1, func=func, **resolution(d))
    R, T = tb.relative()
    f = tb.m[0] * tb.grad_res(tb.pos[0]) + tb.m[1] * tb.grad_res(tb.pos[1])      # must vanish (momentum conservation)
    return R, T, float(np.linalg.norm(f) * d * d)


def make_table(func, nproc):
    """Relative acceleration of two equal masses on the grid D_GRID x A_GRID, merged into a table with the layout of
    qumond_field.py: direct solution for 0.15 <= d <= 3 r_M, single-mass (even-part) solution beyond 4 r_M and below
    0.15 r_M, smooth transition in between."""
    import multiprocessing as mp
    jobs = [(d, al, 0.5, func) for d in D_GRID for al in A_GRID]
    with mp.Pool(nproc) as pool:
        res = np.array(pool.map(_one, jobs, chunksize=1)).reshape(D_GRID.size, A_GRID.size, 3)
    Rd, Td, err = res[:, :, 0], res[:, :, 1], res[:, :, 2]
    print(f"direct two-body table [{func}]: {D_GRID.size} separations x {A_GRID.size} angles; momentum residual (in units of 1/d^2): "
          f"median {np.median(err):.1e}, max {err.max():.1e}")
    src = np.load(_WBO + f"/out/field_{func}.npz")
    u, mu, R, T, PHI = src["u"], src["mu"], src["R"], src["T"], src["PHI"]
    Ra = 0.5 * (R + R[:, ::-1]); Ta = 0.5 * (T - T[:, ::-1]); Pa = 0.5 * (PHI + PHI[:, ::-1])
    # angles 0..180 deg by symmetry: R even, T odd about 90 deg; values at 0 deg taken from 3 deg
    al = np.concatenate([[0.0], A_GRID, 180.0 - A_GRID[-2::-1], [180.0]])
    Rfull = np.concatenate([Rd[:, :1], Rd, Rd[:, -2::-1], Rd[:, :1]], axis=1)
    Tfull = np.concatenate([Td[:, :1], Td[:, :-1], np.zeros((D_GRID.size, 1)), -Td[:, -2::-1], -Td[:, :1]], axis=1)
    sR = CubicSpline(np.log(D_GRID), Rfull, axis=0); sT = CubicSpline(np.log(D_GRID), Tfull, axis=0)
    aq = np.degrees(np.arccos(np.clip(mu, -1, 1)))
    Rn = Ra.copy(); Tn = Ta.copy()
    inside = (u >= np.log(D_GRID[0])) & (u <= np.log(D_GRID[-1]))
    for i in np.flatnonzero(inside):
        r_i = CubicSpline(al, sR(u[i]))(aq); t_i = CubicSpline(al, sT(u[i]))(aq)
        x = np.clip((u[i] - np.log(3.0)) / (np.log(4.0) - np.log(3.0)), 0.0, 1.0); wgt = x * x * (3 - 2 * x)
        xl = np.clip((u[i] - np.log(D_GRID[0])) / (np.log(0.2) - np.log(D_GRID[0])), 0.0, 1.0); wl = xl * xl * (3 - 2 * xl)
        w_dir = (1 - wgt) * wl
        Rn[i] = w_dir * r_i + (1 - w_dir) * Ra[i]; Tn[i] = w_dir * t_i + (1 - w_dir) * Ta[i]
    np.savez_compressed(_WBO + f"/out/field_{func}_2b.npz", u=u, mu=mu, R=Rn, T=Tn, PHI=Pa, info=src["info"],
                        d_grid=D_GRID, a_grid=A_GRID, R_direct=Rd, T_direct=Td, err=err)
    # comparison with the approximation on the direct grid
    Ri, Ti = table_interp(func, 0.0)
    print("comparison on the direct grid: R - 1 and T (direct | approximation), for alpha = 32.5 and 62.5 deg")
    for k in range(0, D_GRID.size, 3):
        line = f"  d = {D_GRID[k]:5.2f}:"
        for ja in (4, 8):
            m_ = np.cos(np.radians(A_GRID[ja]))
            line += f"   R-1 {Rd[k, ja]-1:+.4f} | {float(Ri([np.log(D_GRID[k]), m_])[0])-1:+.4f}   T {Td[k, ja]:+.4f} | {float(Ti([np.log(D_GRID[k]), m_])[0]):+.4f}"
        print(line)


if __name__ == "__main__" and len(_sys.argv) > 1 and _sys.argv[1] == "table":
    make_table(_sys.argv[2], int(_sys.argv[3]) if len(_sys.argv) > 3 else 2)
    raise SystemExit

if __name__ == "__main__":
    func = _sys.argv[1] if len(_sys.argv) > 1 else "simple"
    out = {"func": func}
    print(f"=== Part 1: single mass in the external field, comparison with the Legendre solution (tables of qumond_field.py) [{func}]")
    tb = TwoBody(1.0, 0.0, m1=1.0, func=func)
    Ri, Ti = table_interp(func, 1.0)
    rows = []
    print("   r/r_M    mu     R (this code)  R (table)   diff      T (this code)  T (table)   diff")
    for r in (0.3, 0.6, 1.0, 1.5, 2.5, 4.0, 8.0):
        for mu in (-0.8, -0.3, 0.2, 0.6):
            R, T = tb.single_mass_field(r, mu)
            R0 = float(Ri([np.log(r), mu])[0]); T0 = float(Ti([np.log(r), mu])[0])
            rows.append([r, mu, R, R0, T, T0])
            print(f"   {r:5.2f}  {mu:+.1f}    {R:9.5f}    {R0:9.5f}  {R-R0:+.5f}     {T:9.5f}    {T0:9.5f}  {T-T0:+.5f}")
    rows = np.array(rows)
    out["single_mass_max_abs_diff_R"] = float(np.max(np.abs(rows[:, 2] - rows[:, 3])))
    out["single_mass_max_abs_diff_T"] = float(np.max(np.abs(rows[:, 4] - rows[:, 5])))
    print(f"   largest differences: R {out['single_mass_max_abs_diff_R']:.5f}, T {out['single_mass_max_abs_diff_T']:.5f}")

    print("\n=== Part 2: two masses, direct solution versus the approximation used in the orbit integrations")
    out["two_body"] = []
    for m1, label in ((0.5, "equal masses (f_q = 0)"), (2.0 / 3.0, "mass ratio 2:1 (f_q = 1/3)")):
        fq = 2 * m1 - 1.0
        Ri, Ti = table_interp(func, fq)
        print(f"  {label}")
        print("   d/r_M  alpha    R direct   R approx   diff       T direct   T approx   diff")
        for d in (0.5, 0.8, 1.2, 2.0, 3.0, 5.0):
            for al in (30.0, 60.0, 90.0, 120.0, 150.0) if m1 != 0.5 else (30.0, 60.0, 90.0):
                tb = TwoBody(d, al, m1=m1, func=func, **resolution(d))
                R, T = tb.relative()
                mu = np.cos(np.radians(al))
                R0 = float(Ri([np.log(d), mu])[0]); T0 = float(Ti([np.log(d), mu])[0])
                out["two_body"].append(dict(m1=m1, d=d, alpha=al, R=R, R_approx=R0, T=T, T_approx=T0))
                print(f"   {d:4.1f}   {al:5.0f}   {R:9.5f}  {R0:9.5f}  {R-R0:+.5f}    {T:9.5f}  {T0:9.5f}  {T-T0:+.5f}", flush=True)
    json.dump(out, open(_WBO + f"/out/twobody_{func}.json", "w"), indent=1)
