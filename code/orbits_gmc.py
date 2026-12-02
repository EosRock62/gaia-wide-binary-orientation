"""
Newtonian orbits of wide binaries with the Galactic tide, stellar fly-bys (impulse approximation) and, in addition,
the time-dependent tidal field of passing giant molecular clouds (integrated directly, no impulse approximation).

Units: G*M_tot = 1, length r_M, velocity v_M, time t_M = r_M/v_M.

Cloud model: Plummer spheres (mass M_c, scale a_c) with number surface density Sigma_N in a layer with Gaussian height
distribution (dispersion h_c).  The binary oscillates vertically, z_b(t) = Z sin(nu_z t + phi_z).  A cloud passes with
horizontal relative velocity v_h (drawn flux-weighted from the in-plane velocity ellipsoid) on a straight line with
horizontal impact parameter b_h (uniform in |b_h| < b_max) and height z_c.  With R(t) the position of the cloud
relative to the binary and D^2 = |R|^2 + a_c^2, the acceleration of the separation vector r is

    a_cloud = -G M_c [ r / D^3 - 3 R (R.r) / D^5 ].

The mean vertical compression exerted by the cloud layer is part of the smooth vertical tide (tide_z) and small
compared with it; no correction is applied.
"""
import numpy as np
from numba import njit, prange

MAX_ACTIVE = 64


@njit(cache=True)
def _cloud_tensor(t, na, act, ev_t0, ev_b, ev_zc, ev_v, ev_hx, ev_hy, Z, nuz, phz, gmc, ac2):
    """Sum of the tidal tensors of the active clouds at time t: returns (Txx, Tyy, Tzz, Txy, Txz, Tyz)."""
    txx = 0.0; tyy = 0.0; tzz = 0.0; txy = 0.0; txz = 0.0; tyz = 0.0
    zb = Z * np.sin(nuz * t + phz)
    for m in range(na):
        e = act[m]
        xi = ev_v[e] * (t - ev_t0[e])
        hx = ev_hx[e]; hy = ev_hy[e]
        Rx = -ev_b[e] * hy - xi * hx
        Ry = ev_b[e] * hx - xi * hy
        Rz = ev_zc[e] - zb
        D2 = Rx * Rx + Ry * Ry + Rz * Rz + ac2
        D = np.sqrt(D2)
        f3 = gmc / (D2 * D); f5 = 3.0 * f3 / D2
        txx += -f3 + f5 * Rx * Rx; tyy += -f3 + f5 * Ry * Ry; tzz += -f3 + f5 * Rz * Rz
        txy += f5 * Rx * Ry; txz += f5 * Rx * Rz; tyz += f5 * Ry * Rz
    return txx, tyy, tzz, txy, txz, tyz


@njit(cache=True)
def _acc_g(x, y, z, gx, gy, tide_r, tide_z, T):
    r2 = x * x + y * y + z * z
    r3 = r2 * np.sqrt(r2)
    xg = x * gx + y * gy
    xt = -x * gy + y * gx
    ax = -x / r3 + tide_r * (xg * gx + xt * gy) + T[0] * x + T[3] * y + T[4] * z
    ay = -y / r3 + tide_r * (xg * gy - xt * gx) + T[3] * x + T[1] * y + T[5] * z
    az = -z / r3 - tide_z * z + T[4] * x + T[5] * y + T[2] * z
    return ax, ay, az


@njit(parallel=True, cache=True)
def integrate_gmc(X0, V0, t_end, t_burn, dt_samp, phase0, eta, omega, r_min, r_max, nsamp,
                  tide_r, tide_z, n_p, gmp, VT, vmean, b_lo, b_hi, bfac, seed,
                  Zamp, phz, nuz, sigN, gmc, ac, hc, bmax_c, VH, vhmean):
    """VH: table of flux-weighted horizontal velocities (U, V) of the binary relative to the clouds; vhmean: mean horizontal speed.
    sigN: number surface density of clouds; gmc = M_c/M_tot; ac: Plummer scale; hc: dispersion of cloud heights;
    bmax_c: largest horizontal impact parameter."""
    N = X0.shape[0]
    OX = np.zeros((N, nsamp, 3)); OV = np.zeros((N, nsamp, 3))
    cnt = np.zeros(N, np.int64)
    status = np.zeros(N, np.int64)
    nkick = np.zeros(N, np.int64)
    ncloud = np.zeros(N, np.int64)
    dmin = np.full(N, 1e30)                      # closest approach to a cloud centre
    MT = VT.shape[0]; MH = VH.shape[0]
    ac2 = ac * ac
    for i in prange(N):
        np.random.seed(seed + i)
        # ---------- cloud passages of this binary ----------
        ne_c = 0
        if sigN > 0.0:
            ne_c = np.random.poisson(sigN * 2.0 * bmax_c * vhmean * t_end[i])
        ev_t0 = np.empty(ne_c); ev_b = np.empty(ne_c); ev_zc = np.empty(ne_c); ev_v = np.empty(ne_c)
        ev_hx = np.empty(ne_c); ev_hy = np.empty(ne_c); ev_s = np.empty(ne_c); ev_e = np.empty(ne_c)
        for m in range(ne_c):
            j = int(np.random.random() * MH)
            U = VH[j, 0]; Vv = VH[j, 1]
            vh = np.sqrt(U * U + Vv * Vv)
            t0 = np.random.random() * t_end[i]
            a = omega * t0 + phase0[i]
            ca = np.cos(a); sa = np.sin(a)
            ev_hx[m] = (U * ca - Vv * sa) / vh; ev_hy[m] = (U * sa + Vv * ca) / vh
            ev_v[m] = vh; ev_t0[m] = t0
            ev_b[m] = bmax_c * (2.0 * np.random.random() - 1.0)
            ev_zc[m] = hc * np.random.normal()
            tau = 1.5 * bmax_c / vh
            ev_s[m] = t0 - tau; ev_e[m] = t0 + tau
        order = np.argsort(ev_s)
        nxt = 0
        act = np.zeros(MAX_ACTIVE, np.int64); na = 0
        ncloud[i] = ne_c
        Z = Zamp[i]; pz = phz[i]
        # ---------- orbit ----------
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
            # update the list of active clouds
            m = 0
            while m < na:
                if ev_e[act[m]] < t:
                    act[m] = act[na - 1]; na -= 1
                else:
                    m += 1
            while nxt < ne_c and ev_s[order[nxt]] <= t + dt:
                if na < MAX_ACTIVE and ev_e[order[nxt]] >= t:
                    act[na] = order[nxt]; na += 1
                nxt += 1
            T0 = _cloud_tensor(t, na, act, ev_t0, ev_b, ev_zc, ev_v, ev_hx, ev_hy, Z, nuz, pz, gmc, ac2)
            T1 = _cloud_tensor(t + 0.5 * dt, na, act, ev_t0, ev_b, ev_zc, ev_v, ev_hx, ev_hy, Z, nuz, pz, gmc, ac2)
            T2 = _cloud_tensor(t + dt, na, act, ev_t0, ev_b, ev_zc, ev_v, ev_hx, ev_hy, Z, nuz, pz, gmc, ac2)
            a0 = omega * t + ph
            g0x, g0y = np.cos(a0), np.sin(a0)
            a1 = omega * (t + 0.5 * dt) + ph
            g1x, g1y = np.cos(a1), np.sin(a1)
            a2 = omega * (t + dt) + ph
            g2x, g2y = np.cos(a2), np.sin(a2)
            k1x, k1y, k1z = _acc_g(x, y, z, g0x, g0y, tide_r, tide_z, T0)
            x2 = x + 0.5 * dt * vx; y2 = y + 0.5 * dt * vy; z2 = z + 0.5 * dt * vz
            vx2 = vx + 0.5 * dt * k1x; vy2 = vy + 0.5 * dt * k1y; vz2 = vz + 0.5 * dt * k1z
            k2x, k2y, k2z = _acc_g(x2, y2, z2, g1x, g1y, tide_r, tide_z, T1)
            x3 = x + 0.5 * dt * vx2; y3 = y + 0.5 * dt * vy2; z3 = z + 0.5 * dt * vz2
            vx3 = vx + 0.5 * dt * k2x; vy3 = vy + 0.5 * dt * k2y; vz3 = vz + 0.5 * dt * k2z
            k3x, k3y, k3z = _acc_g(x3, y3, z3, g1x, g1y, tide_r, tide_z, T1)
            x4 = x + dt * vx3; y4 = y + dt * vy3; z4 = z + dt * vz3
            vx4 = vx + dt * k3x; vy4 = vy + dt * k3y; vz4 = vz + dt * k3z
            k4x, k4y, k4z = _acc_g(x4, y4, z4, g2x, g2y, tide_r, tide_z, T2)
            x += dt * (vx + 2 * vx2 + 2 * vx3 + vx4) / 6.0
            y += dt * (vy + 2 * vy2 + 2 * vy3 + vy4) / 6.0
            z += dt * (vz + 2 * vz2 + 2 * vz3 + vz4) / 6.0
            vx += dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6.0
            vy += dt * (k1y + 2 * k2y + 2 * k3y + k4y) / 6.0
            vz += dt * (k1z + 2 * k2z + 2 * k3z + k4z) / 6.0
            t += dt
            # closest approach bookkeeping (diagnostic only)
            zb = Z * np.sin(nuz * t + pz)
            for m in range(na):
                e = act[m]
                xi = ev_v[e] * (t - ev_t0[e])
                dd = np.sqrt(ev_b[e] ** 2 + xi * xi + (ev_zc[e] - zb) ** 2)
                if dd < dmin[i]:
                    dmin[i] = dd
            # ---------- stellar fly-bys in this time step (impulse approximation) ----------
            if n_p > 0.0:
                bmax = bfac * r
                if bmax < b_lo:
                    bmax = b_lo
                if bmax > b_hi:
                    bmax = b_hi
                lam = n_p * np.pi * bmax * bmax * vmean * dt
                ne = np.random.poisson(lam)
                for _ in range(ne):
                    j = int(np.random.random() * MT)
                    U = VT[j, 0]; Vv = VT[j, 1]; W = VT[j, 2]
                    sp = np.sqrt(U * U + Vv * Vv + W * W)
                    px = U * g2x - Vv * g2y; py = U * g2y + Vv * g2x; pz_ = W
                    hx = px / sp; hy = py / sp; hz = pz_ / sp
                    if abs(hz) < 0.9:
                        e1x = hy; e1y = -hx; e1z = 0.0
                    else:
                        e1x = 0.0; e1y = hz; e1z = -hy
                    nn = np.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
                    e1x /= nn; e1y /= nn; e1z /= nn
                    e2x = hy * e1z - hz * e1y; e2y = hz * e1x - hx * e1z; e2z = hx * e1y - hy * e1x
                    rho = bmax * np.sqrt(np.random.random()); phi = 2 * np.pi * np.random.random()
                    bx = rho * (np.cos(phi) * e1x + np.sin(phi) * e2x)
                    by = rho * (np.cos(phi) * e1y + np.sin(phi) * e2y)
                    bz = rho * (np.cos(phi) * e1z + np.sin(phi) * e2z)
                    w2x = bx - 0.5 * x; w2y = by - 0.5 * y; w2z = bz - 0.5 * z
                    d2 = w2x * hx + w2y * hy + w2z * hz
                    w2x -= d2 * hx; w2y -= d2 * hy; w2z -= d2 * hz
                    q2 = w2x * w2x + w2y * w2y + w2z * w2z
                    w1x = bx + 0.5 * x; w1y = by + 0.5 * y; w1z = bz + 0.5 * z
                    d1 = w1x * hx + w1y * hy + w1z * hz
                    w1x -= d1 * hx; w1y -= d1 * hy; w1z -= d1 * hz
                    q1 = w1x * w1x + w1y * w1y + w1z * w1z
                    f = 2.0 * gmp / sp
                    vx += f * (w2x / q2 - w1x / q1)
                    vy += f * (w2y / q2 - w1y / q1)
                    vz += f * (w2z / q2 - w1z / q1)
                    nkick[i] += 1
            if t >= tnext:
                a = omega * t + ph
                ca, sa = np.cos(a), np.sin(a)
                OX[i, k, 0] = ca * x + sa * y; OX[i, k, 1] = -sa * x + ca * y; OX[i, k, 2] = z
                OV[i, k, 0] = ca * vx + sa * vy; OV[i, k, 1] = -sa * vx + ca * vy; OV[i, k, 2] = vz
                k += 1
                tnext += dt_samp[i]
        cnt[i] = k
    return OX, OV, cnt, status, nkick, ncloud, dmin
