"""
QUMOND field of a point mass in a homogeneous external field (axisymmetric).

Units: G*M = 1, a0 = 1  ->  lengths in r_M = sqrt(GM/a0) (MOND radius),
accelerations in a0, velocities in v_M = (GM*a0)^(1/4).

Field equation:  div g = div( nu(|g_N|/a0) g_N ),  curl g = 0,
g_N = g_Ne * z^  -  r^/r^2   (external Newtonian field + point mass).
Decomposition: g = nu_e*g_Ne*z^ + g_i,  g_i = -r^/r^2 + g_ph,  g_ph = -grad Phi_ph,
Laplace(Phi_ph) = q := -grad(nu).g_N   (phantom density times 4 pi G).
Solution by a Legendre expansion in cos(theta), theta = angle to the field axis.

Output: tables R(u,mu), T(u,mu), PHI(u,mu) with u = ln r, mu = cos(theta):
    g_r     = -R / r^2
    g_theta =  T * sin(theta) / r^2
    Phi_int =  PHI / r            (total internal potential, Newton: PHI = -1)
Cartesian (field axis ghat):  a = (-R + T*mu) x / r^3  -  (T / r^2) ghat
"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np
from numpy.polynomial.legendre import leggauss


# ---------- interpolating functions nu(y), y = g_N/a0 ----------
def nu_simple(y):
    return 0.5 + np.sqrt(0.25 + 1.0 / y)

def dnu_simple(y):
    return -0.5 / (y * y * np.sqrt(0.25 + 1.0 / y))

def nu_mls(y):   # McGaugh-Lelli-Schombert (RAR)
    return 1.0 / (-np.expm1(-np.sqrt(y)))

def dnu_mls(y):
    sy = np.sqrt(y)
    e = np.exp(-sy)
    return -e / (2.0 * sy * (1.0 - e) ** 2)

def nu_standard(y):
    return np.sqrt(0.5 + np.sqrt(0.25 + 1.0 / (y * y)))

def dnu_standard(y):
    w = np.sqrt(0.25 + 1.0 / (y * y))
    return -1.0 / (2.0 * np.sqrt(0.5 + w) * w * y ** 3)

NU = {"simple": (nu_simple, dnu_simple), "mls": (nu_mls, dnu_mls),
      "standard": (nu_standard, dnu_standard)}


def solve_gNe(g_e, nu):
    """Newtonian part g_Ne of the external field from nu(g_Ne)*g_Ne = g_e."""
    lo, hi = 1e-6, g_e
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if nu(mid) * mid > g_e:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def legendre_table(mu, lmax):
    """P_l(mu) and dP_l/dmu for l = 0..lmax (recursion)."""
    P = np.zeros((lmax + 1, mu.size))
    dP = np.zeros((lmax + 1, mu.size))
    P[0] = 1.0
    if lmax >= 1:
        P[1] = mu
        dP[1] = 1.0
    for l in range(1, lmax):
        P[l + 1] = ((2 * l + 1) * mu * P[l] - l * P[l - 1]) / (l + 1)
        dP[l + 1] = dP[l - 1] + (2 * l + 1) * P[l]
    return P, dP


def solve_field(g_e=1.785, func="simple", lmax=60, n_mu=768, n_r=6000,
                rmin=1e-3, rmax=1e4, out_nu=1601, out_nmu=401,
                out_rmin=1e-3, out_rmax=1e3, verbose=True):
    nu, dnu = NU[func]
    gNe = solve_gNe(g_e, nu)
    nu_e = nu(gNe)
    K_e = gNe * dnu(gNe) / nu_e
    if verbose:
        print(f"[{func}] g_e={g_e}: g_Ne={gNe:.5f}, nu_e={nu_e:.5f}, K_e={K_e:.5f}")

    # --- source term q(r,mu) on Gauss-Legendre nodes ---
    mu, w = leggauss(n_mu)
    u = np.linspace(np.log(rmin), np.log(rmax), n_r)
    r = np.exp(u)
    du = u[1] - u[0]
    R_, MU = np.meshgrid(r, mu, indexing="ij")
    sin2 = 1.0 - MU * MU
    A = gNe ** 2 + R_ ** -4 - 2.0 * gNe * MU * R_ ** -2
    A = np.maximum(A, 1e-300)
    y = np.sqrt(A)
    gy_dot_gN = ((-4.0 * R_ ** -5 + 4.0 * gNe * MU * R_ ** -3) * (gNe * MU - R_ ** -2)
                 - 2.0 * gNe ** 2 * sin2 * R_ ** -3) / (2.0 * y)
    q = -dnu(y) * gy_dot_gN                          # (n_r, n_mu)

    P, dP = legendre_table(mu, lmax)                 # (L+1, n_mu)
    ls = np.arange(lmax + 1)
    ql = (q * w[None, :]) @ P.T * (2 * ls + 1)[None, :] / 2.0   # (n_r, L+1)

    # --- radial integrals (scaled recursion, trapezoidal rule in u) ---
    Al = np.zeros_like(ql)
    Bl = np.zeros_like(ql)
    f = ql * (r ** 2)[:, None]                       # q_l r^2 (integrand in u: q_l r'^2 * weight)
    ratio = np.exp(-du)                              # r_i / r_{i+1}
    # inner contribution r < rmin: q ~ 2/r' (Newtonian regime, l = 0 only):  A_0(rmin) = rmin
    Al[0, 0] = r[0] * (2.0 if func == "simple" else 0.0) / 2.0
    for i in range(n_r - 1):
        wl = ratio ** (ls + 1)
        Al[i + 1] = Al[i] * wl + 0.5 * du * (f[i] * wl + f[i + 1])
    # outer contribution r > rmax: q_2 = C / r'^3, C = -2 nu_e K_e  ->  B_2(rmax) = C/(3 rmax)
    Bl[-1, 2] = (-2.0 * nu_e * K_e) / (3.0 * r[-1])
    for i in range(n_r - 2, -1, -1):
        wl = ratio ** ls
        Bl[i] = Bl[i + 1] * wl + 0.5 * du * (f[i] + f[i + 1] * wl)

    Phil = -(Al + Bl) / (2 * ls + 1)[None, :]                    # Phi_l(r)
    dPhil = ((ls + 1)[None, :] * Al - ls[None, :] * Bl) / ((2 * ls + 1)[None, :] * r[:, None])

    # --- output grid ---
    uo = np.linspace(np.log(out_rmin), np.log(out_rmax), out_nu)
    ro = np.exp(uo)
    muo = np.linspace(-1.0, 1.0, out_nmu)
    Po, dPo = legendre_table(muo, lmax)
    Phil_o = np.empty((out_nu, lmax + 1))
    dPhil_o = np.empty((out_nu, lmax + 1))
    for l in ls:
        Phil_o[:, l] = np.interp(uo, u, Phil[:, l])
        dPhil_o[:, l] = np.interp(uo, u, dPhil[:, l])
    phi_ph = Phil_o @ Po                               # (out_nu, out_nmu)
    g_ph_r = -(dPhil_o @ Po)
    T_over = (Phil_o @ dPo)                            # g_ph_theta = sin(theta)/r * sum Phi_l P_l'
    Rtab = 1.0 - g_ph_r * ro[:, None] ** 2             # g_r = -R/r^2
    Ttab = T_over * ro[:, None]                        # g_theta = T sin(theta)/r^2
    PHItab = -1.0 + phi_ph * ro[:, None]               # Phi_int = PHI/r
    info = dict(g_e=g_e, func=func, gNe=gNe, nu_e=nu_e, K_e=K_e, lmax=lmax,
                n_mu=n_mu, n_r=n_r)
    return dict(u=uo, mu=muo, R=Rtab, T=Ttab, PHI=PHItab, info=info,
                r_src=r, ql=ql, Al=Al, Bl=Bl)


def checks(sol):
    info = sol["info"]
    u, mu, R, T = sol["u"], sol["mu"], sol["R"], sol["T"]
    r = np.exp(u)
    nu_e, K_e = info["nu_e"], info["K_e"]
    print("  check of the asymptotic form (r -> large):")
    for rr in (10, 30, 100, 300):
        i = np.argmin(np.abs(r - rr))
        R_ax, R_eq = R[i, -1], R[i, mu.size // 2]
        print(f"   r={r[i]:7.1f}: R(axis)={R_ax:.4f} (expected {nu_e:.4f}), "
              f"R(equator)={R_eq:.4f} (expected {nu_e*(1+K_e/2):.4f}), "
              f"T(mu=0.5)={T[i, np.argmin(np.abs(mu-0.5))]:.4f} (expected {nu_e*K_e*0.5:.4f})")
    print("  angle-averaged radial boost eta(r) = <R>:")
    for rr in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10, 30):
        i = np.argmin(np.abs(r - rr))
        eta = np.trapezoid(R[i], mu) / 2.0
        print(f"   r/r_M={r[i]:6.2f}: eta={eta:.4f}  axis={R[i,-1]:.4f}  anti-axis={R[i,0]:.4f}  equator={R[i, mu.size//2]:.4f}")


if __name__ == "__main__":
    import sys, pickle
    for func in ("simple", "mls"):
        sol = solve_field(func=func)
        checks(sol)
        np.savez_compressed(_WBO + f"/out/field_{func}.npz", u=sol["u"], mu=sol["mu"],
                            R=sol["R"], T=sol["T"], PHI=sol["PHI"],
                            info=np.array([sol["info"]["g_e"], sol["info"]["gNe"],
                                           sol["info"]["nu_e"], sol["info"]["K_e"]]))
