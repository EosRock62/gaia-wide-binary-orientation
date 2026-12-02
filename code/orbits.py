"""
Orbit integration of wide binaries in the anisotropic QUMOND potential (external field of the Milky Way).
Units: GM = 1 (total mass), a0 = 1.  The field axis (direction of the Galactic centre) lies in the x-y plane
and optionally rotates about z with angular velocity omega (Galactic rotation).
Positions are stored in the co-rotating frame: x = direction of the Galactic centre, z = north Galactic pole.
"""
import numpy as np
from numba import njit, prange


def load_tables(path, f_q=1.0):
    """Load the tables; f_q scales the odd (dipole) part: 1 = test particle, 0 = equal masses."""
    d = np.load(path)
    u, mu, R, T, PHI = d["u"], d["mu"], d["R"], d["T"], d["PHI"]
    Rm, Tm, Pm = R[:, ::-1], T[:, ::-1], PHI[:, ::-1]
    R_q = 0.5 * (R + Rm) + f_q * 0.5 * (R - Rm)
    T_q = 0.5 * (T - Tm) + f_q * 0.5 * (T + Tm)      # even potential <-> T odd in mu
    P_q = 0.5 * (PHI + Pm) + f_q * 0.5 * (PHI - Pm)
    # tame the singularity of T on the axis at the null point of the Newtonian field (sin(theta)=0 there)
    T_q = np.clip(T_q, -5.0, 5.0)
    return u, mu, np.ascontiguousarray(R_q), np.ascontiguousarray(T_q), np.ascontiguousarray(P_q), d["info"]


def newton_tables(u, mu):
    R = np.ones((u.size, mu.size)); T = np.zeros((u.size, mu.size)); P = -np.ones((u.size, mu.size))
    return R, T, P


@njit(cache=True, fastmath=False)
def _interp(tab, fu, fm, nu_, nm_):
    iu = int(fu)
    if iu < 0:
        iu = 0; fu = 0.0
    if iu > nu_ - 2:
        iu = nu_ - 2; fu = nu_ - 1.0
    im = int(fm)
    if im < 0:
        im = 0; fm = 0.0
    if im > nm_ - 2:
        im = nm_ - 2; fm = nm_ - 1.0
    a = fu - iu; b = fm - im
    return ((1 - a) * (1 - b) * tab[iu, im] + a * (1 - b) * tab[iu + 1, im]
            + (1 - a) * b * tab[iu, im + 1] + a * b * tab[iu + 1, im + 1])


@njit(cache=True)
def _acc(x, y, z, gx, gy, u0, du, dmu, Rt, Tt):
    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    mu = (x * gx + y * gy) / r
    fu = (np.log(r) - u0) / du
    fm = (mu + 1.0) / dmu
    nu_, nm_ = Rt.shape
    if fu < 0.0:
        R = 1.0; T = 0.0
    else:
        R = _interp(Rt, fu, fm, nu_, nm_)
        T = _interp(Tt, fu, fm, nu_, nm_)
    c = (-R + T * mu) / (r2 * r)
    d = -T / r2
    return c * x + d * gx, c * y + d * gy, c * z


@njit(cache=True)
def _phi(x, y, z, gx, gy, u0, du, dmu, Pt):
    r = np.sqrt(x * x + y * y + z * z)
    mu = (x * gx + y * gy) / r
    fu = (np.log(r) - u0) / du
    fm = (mu + 1.0) / dmu
    nu_, nm_ = Pt.shape
    if fu < 0.0:
        return -1.0 / r
    return _interp(Pt, fu, fm, nu_, nm_) / r


@njit(parallel=True, cache=True)
def integrate(X0, V0, t_end, t_burn, dt_samp, phase0, eta, u0, du, dmu, Rt, Tt, Pt,
              omega, r_min, r_max, nsamp):
    N = X0.shape[0]
    OX = np.zeros((N, nsamp, 3)); OV = np.zeros((N, nsamp, 3))
    cnt = np.zeros(N, np.int64)
    status = np.zeros(N, np.int64)        # 0 ok, 1 too close (collision), 2 escaped
    dE = np.zeros(N)
    for i in prange(N):
        x, y, z = X0[i, 0], X0[i, 1], X0[i, 2]
        vx, vy, vz = V0[i, 0], V0[i, 1], V0[i, 2]
        t = 0.0
        ph = phase0[i]
        tnext = t_burn[i] + dt_samp[i] * 0.5
        E0 = 0.5 * (vx * vx + vy * vy + vz * vz) + _phi(x, y, z, np.cos(ph), np.sin(ph), u0, du, dmu, Pt)
        k = 0
        while t < t_end[i] and k < nsamp:
            r = np.sqrt(x * x + y * y + z * z)
            if r < r_min:
                status[i] = 1; break
            if r > r_max:
                status[i] = 2; break
            dt = eta * r ** 1.5
            # RK4
            a0 = omega * t + ph
            g0x, g0y = np.cos(a0), np.sin(a0)
            a1 = omega * (t + 0.5 * dt) + ph
            g1x, g1y = np.cos(a1), np.sin(a1)
            a2 = omega * (t + dt) + ph
            g2x, g2y = np.cos(a2), np.sin(a2)
            k1x, k1y, k1z = _acc(x, y, z, g0x, g0y, u0, du, dmu, Rt, Tt)
            x2 = x + 0.5 * dt * vx; y2 = y + 0.5 * dt * vy; z2 = z + 0.5 * dt * vz
            vx2 = vx + 0.5 * dt * k1x; vy2 = vy + 0.5 * dt * k1y; vz2 = vz + 0.5 * dt * k1z
            k2x, k2y, k2z = _acc(x2, y2, z2, g1x, g1y, u0, du, dmu, Rt, Tt)
            x3 = x + 0.5 * dt * vx2; y3 = y + 0.5 * dt * vy2; z3 = z + 0.5 * dt * vz2
            vx3 = vx + 0.5 * dt * k2x; vy3 = vy + 0.5 * dt * k2y; vz3 = vz + 0.5 * dt * k2z
            k3x, k3y, k3z = _acc(x3, y3, z3, g1x, g1y, u0, du, dmu, Rt, Tt)
            x4 = x + dt * vx3; y4 = y + dt * vy3; z4 = z + dt * vz3
            vx4 = vx + dt * k3x; vy4 = vy + dt * k3y; vz4 = vz + dt * k3z
            k4x, k4y, k4z = _acc(x4, y4, z4, g2x, g2y, u0, du, dmu, Rt, Tt)
            x += dt * (vx + 2 * vx2 + 2 * vx3 + vx4) / 6.0
            y += dt * (vy + 2 * vy2 + 2 * vy3 + vy4) / 6.0
            z += dt * (vz + 2 * vz2 + 2 * vz3 + vz4) / 6.0
            vx += dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6.0
            vy += dt * (k1y + 2 * k2y + 2 * k3y + k4y) / 6.0
            vz += dt * (k1z + 2 * k2z + 2 * k3z + k4z) / 6.0
            t += dt
            if t >= tnext:
                a = omega * t + ph
                ca, sa = np.cos(a), np.sin(a)
                OX[i, k, 0] = ca * x + sa * y; OX[i, k, 1] = -sa * x + ca * y; OX[i, k, 2] = z
                OV[i, k, 0] = ca * vx + sa * vy; OV[i, k, 1] = -sa * vx + ca * vy; OV[i, k, 2] = vz
                k += 1
                tnext += dt_samp[i]
        cnt[i] = k
        a = omega * t + ph
        if omega == 0.0 and status[i] == 0:
            E1 = 0.5 * (vx * vx + vy * vy + vz * vz) + _phi(x, y, z, np.cos(a), np.sin(a), u0, du, dmu, Pt)
            dE[i] = (E1 - E0) / abs(E0)
    return OX, OV, cnt, status, dE


def eta_of_a(u, mu, R, a):
    """Angle-averaged radial boost at radius a."""
    eta_r = np.trapezoid(R, mu, axis=1) / 2.0
    return np.interp(np.log(a), u, eta_r)


def initial_conditions(N, rng, u, mu, R, a_lo=0.05, a_hi=8.0, e_alpha=1.0, e_max=0.98):
    a = np.exp(rng.uniform(np.log(a_lo), np.log(a_hi), N))
    e = e_max * rng.uniform(0, 1, N) ** (1.0 / (e_alpha + 1.0))
    eta = eta_of_a(u, mu, R, a)
    vc = np.sqrt(eta / a)
    # isotropic orientation: position direction and tangential direction
    rhat = rng.normal(size=(N, 3)); rhat /= np.linalg.norm(rhat, axis=1)[:, None]
    tmp = rng.normal(size=(N, 3))
    that = tmp - np.sum(tmp * rhat, axis=1)[:, None] * rhat
    that /= np.linalg.norm(that, axis=1)[:, None]
    sgn = rng.choice([-1.0, 1.0], N)
    vdir = np.sqrt(1 - e ** 2)[:, None] * that + (sgn * e)[:, None] * rhat
    X0 = a[:, None] * rhat
    V0 = vc[:, None] * vdir
    P = 2 * np.pi * a ** 1.5 / np.sqrt(eta)
    return X0, V0, a, e, P


def observe(OX, OV, cnt, rng, n_los=3):
    """Random lines of sight; returns s (projected separation), vtilde, mu_s, mu_n, v-r angle quantities."""
    N, ns, _ = OX.shape
    mask = np.arange(ns)[None, :] < cnt[:, None]
    X = OX[mask]; V = OV[mask]
    orb = np.repeat(np.arange(N), cnt)
    out = []
    for _ in range(n_los):
        n = rng.normal(size=X.shape); n /= np.linalg.norm(n, axis=1)[:, None]
        sp = X - np.sum(X * n, axis=1)[:, None] * n
        vp = V - np.sum(V * n, axis=1)[:, None] * n
        s = np.linalg.norm(sp, axis=1)
        v = np.linalg.norm(vp, axis=1)
        vt = v * np.sqrt(s)
        mu_s = sp[:, 0] / s
        mu_n = n[:, 0]
        cos_vr = np.sum(sp * vp, axis=1) / (s * v)
        r3 = np.linalg.norm(X, axis=1)
        out.append(np.column_stack([s, vt, mu_s, mu_n, cos_vr, r3, orb]))
    return np.vstack(out)


# ------------------------------------------------------------------------------------------------
# Extension: Newtonian Galactic tidal field (in the inertially oriented frame):
#   a_tide = tide_r * [ (x.g) g - (x.t) t ] - tide_z * z * zhat,   t = zhat x g
# tide_r = Omega^2 (flat rotation curve), tide_z = nu_z^2 (vertical oscillation frequency)
@njit(cache=True)
def _acc_t(x, y, z, gx, gy, u0, du, dmu, Rt, Tt, tide_r, tide_z):
    ax, ay, az = _acc(x, y, z, gx, gy, u0, du, dmu, Rt, Tt)
    xg = x * gx + y * gy
    xt = -x * gy + y * gx
    ax += tide_r * (xg * gx - xt * (-gy))
    ay += tide_r * (xg * gy - xt * gx)
    az += -tide_z * z
    return ax, ay, az


@njit(parallel=True, cache=True)
def integrate_t(X0, V0, t_end, t_burn, dt_samp, phase0, eta, u0, du, dmu, Rt, Tt,
                omega, r_min, r_max, nsamp, tide_r, tide_z):
    N = X0.shape[0]
    OX = np.zeros((N, nsamp, 3)); OV = np.zeros((N, nsamp, 3))
    cnt = np.zeros(N, np.int64)
    status = np.zeros(N, np.int64)
    for i in prange(N):
        x, y, z = X0[i, 0], X0[i, 1], X0[i, 2]
        vx, vy, vz = V0[i, 0], V0[i, 1], V0[i, 2]
        t = 0.0
        ph = phase0[i]
        tnext = t_burn[i] + dt_samp[i] * 0.5
        k = 0
        while t < t_end[i] and k < nsamp:
            r = np.sqrt(x * x + y * y + z * z)
            if r < r_min:
                status[i] = 1; break
            if r > r_max:
                status[i] = 2; break
            dt = eta * r ** 1.5
            a0 = omega * t + ph
            g0x, g0y = np.cos(a0), np.sin(a0)
            a1 = omega * (t + 0.5 * dt) + ph
            g1x, g1y = np.cos(a1), np.sin(a1)
            a2 = omega * (t + dt) + ph
            g2x, g2y = np.cos(a2), np.sin(a2)
            k1x, k1y, k1z = _acc_t(x, y, z, g0x, g0y, u0, du, dmu, Rt, Tt, tide_r, tide_z)
            x2 = x + 0.5 * dt * vx; y2 = y + 0.5 * dt * vy; z2 = z + 0.5 * dt * vz
            vx2 = vx + 0.5 * dt * k1x; vy2 = vy + 0.5 * dt * k1y; vz2 = vz + 0.5 * dt * k1z
            k2x, k2y, k2z = _acc_t(x2, y2, z2, g1x, g1y, u0, du, dmu, Rt, Tt, tide_r, tide_z)
            x3 = x + 0.5 * dt * vx2; y3 = y + 0.5 * dt * vy2; z3 = z + 0.5 * dt * vz2
            vx3 = vx + 0.5 * dt * k2x; vy3 = vy + 0.5 * dt * k2y; vz3 = vz + 0.5 * dt * k2z
            k3x, k3y, k3z = _acc_t(x3, y3, z3, g1x, g1y, u0, du, dmu, Rt, Tt, tide_r, tide_z)
            x4 = x + dt * vx3; y4 = y + dt * vy3; z4 = z + dt * vz3
            vx4 = vx + dt * k3x; vy4 = vy + dt * k3y; vz4 = vz + dt * k3z
            k4x, k4y, k4z = _acc_t(x4, y4, z4, g2x, g2y, u0, du, dmu, Rt, Tt, tide_r, tide_z)
            x += dt * (vx + 2 * vx2 + 2 * vx3 + vx4) / 6.0
            y += dt * (vy + 2 * vy2 + 2 * vy3 + vy4) / 6.0
            z += dt * (vz + 2 * vz2 + 2 * vz3 + vz4) / 6.0
            vx += dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6.0
            vy += dt * (k1y + 2 * k2y + 2 * k3y + k4y) / 6.0
            vz += dt * (k1z + 2 * k2z + 2 * k3z + k4z) / 6.0
            t += dt
            if t >= tnext:
                a = omega * t + ph
                ca, sa = np.cos(a), np.sin(a)
                OX[i, k, 0] = ca * x + sa * y; OX[i, k, 1] = -sa * x + ca * y; OX[i, k, 2] = z
                OV[i, k, 0] = ca * vx + sa * vy; OV[i, k, 1] = -sa * vx + ca * vy; OV[i, k, 2] = vz
                k += 1
                tnext += dt_samp[i]
        cnt[i] = k
    return OX, OV, cnt, status
