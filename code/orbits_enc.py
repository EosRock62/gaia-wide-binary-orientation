"""
Newtonian orbits of wide binaries with the Galactic tidal field AND fly-bys of field stars (impulse approximation).
Units: G*M_tot = 1, length r_M, velocity v_M, time t_M = r_M/v_M.
Field stars: number density n_p, mass m_p (gmp = m_p/M_tot), relative velocity drawn from an anisotropic Gaussian
(sigU towards the Galactic centre, sigV along rotation, sigW perpendicular to the plane), flux-weighted.
Each fly-by: straight path, impact parameter b uniform in the disc |b| < bmax(r) = clip(bfac*r, b_lo, b_hi);
impulse on each star exactly in the impulse approximation: dv_i = 2 G m_p / V * b_i / |b_i|^2.
"""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _acc_nt(x, y, z, gx, gy, tide_r, tide_z):
    r2 = x * x + y * y + z * z
    r3 = r2 * np.sqrt(r2)
    xg = x * gx + y * gy
    xt = -x * gy + y * gx
    ax = -x / r3 + tide_r * (xg * gx + xt * gy)
    ay = -y / r3 + tide_r * (xg * gy - xt * gx)
    az = -z / r3 - tide_z * z
    return ax, ay, az


@njit(parallel=True, cache=True)
def integrate_enc(X0, V0, t_end, t_burn, dt_samp, phase0, eta, omega, r_min, r_max, nsamp,
                  tide_r, tide_z, n_p, gmp, VT, vmean, b_lo, b_hi, bfac, seed):
    N = X0.shape[0]
    OX = np.zeros((N, nsamp, 3)); OV = np.zeros((N, nsamp, 3))
    cnt = np.zeros(N, np.int64)
    status = np.zeros(N, np.int64)
    nkick = np.zeros(N, np.int64)
    MT = VT.shape[0]
    for i in prange(N):
        np.random.seed(seed + i)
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
            k1x, k1y, k1z = _acc_nt(x, y, z, g0x, g0y, tide_r, tide_z)
            x2 = x + 0.5 * dt * vx; y2 = y + 0.5 * dt * vy; z2 = z + 0.5 * dt * vz
            vx2 = vx + 0.5 * dt * k1x; vy2 = vy + 0.5 * dt * k1y; vz2 = vz + 0.5 * dt * k1z
            k2x, k2y, k2z = _acc_nt(x2, y2, z2, g1x, g1y, tide_r, tide_z)
            x3 = x + 0.5 * dt * vx2; y3 = y + 0.5 * dt * vy2; z3 = z + 0.5 * dt * vz2
            vx3 = vx + 0.5 * dt * k2x; vy3 = vy + 0.5 * dt * k2y; vz3 = vz + 0.5 * dt * k2z
            k3x, k3y, k3z = _acc_nt(x3, y3, z3, g1x, g1y, tide_r, tide_z)
            x4 = x + dt * vx3; y4 = y + dt * vy3; z4 = z + dt * vz3
            vx4 = vx + dt * k3x; vy4 = vy + dt * k3y; vz4 = vz + dt * k3z
            k4x, k4y, k4z = _acc_nt(x4, y4, z4, g2x, g2y, tide_r, tide_z)
            x += dt * (vx + 2 * vx2 + 2 * vx3 + vx4) / 6.0
            y += dt * (vy + 2 * vy2 + 2 * vy3 + vy4) / 6.0
            z += dt * (vz + 2 * vz2 + 2 * vz3 + vz4) / 6.0
            vx += dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6.0
            vy += dt * (k1y + 2 * k2y + 2 * k3y + k4y) / 6.0
            vz += dt * (k1z + 2 * k2z + 2 * k3z + k4z) / 6.0
            t += dt
            # ---------- fly-bys in this time step ----------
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
                    # Galactic axes -> inertially oriented frame (g = direction of the Galactic centre)
                    px = U * g2x - Vv * g2y; py = U * g2y + Vv * g2x; pz = W
                    hx = px / sp; hy = py / sp; hz = pz / sp
                    # orthonormal basis perpendicular to the direction of motion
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
                    # star 2 at +r/2, star 1 at -r/2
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
    return OX, OV, cnt, status, nkick
