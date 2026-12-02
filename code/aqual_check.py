"""Independent cross-check of the prediction: analytic AQUAL potential in the regime dominated by the external field,
Phi = -A / sqrt(y^2 + z^2 + x^2/q^2)   (field axis x; A = 1/(mu_e*sqrt(1+L_e)), q^2 = 1+L_e),
simple interpolating function mu(x) = x/(1+x), g_e = 1.785 a0.  Separate integrator, separate force formula."""
import numpy as np, time
from numba import njit, prange
from orbits import observe

ge = 1.785
mu_e = ge / (1 + ge); L_e = 1 / (1 + ge)
q2 = 1 + L_e; A = 1 / (mu_e * np.sqrt(q2))
print(f"mu_e={mu_e:.4f}, L_e={L_e:.4f}, A={A:.4f}; potential depth axis/equator = {np.sqrt(q2):.4f}")

@njit(parallel=True, cache=True)
def integ(X0, V0, tburn, dts, nsamp, eta, A, q2, newton):
    N = X0.shape[0]
    OX = np.zeros((N, nsamp, 3)); OV = np.zeros((N, nsamp, 3)); cnt = np.zeros(N, np.int64)
    for i in prange(N):
        s = np.zeros(6)
        for k in range(3):
            s[k] = X0[i, k]; s[3 + k] = V0[i, k]
        t = 0.0; tn = tburn[i]; k = 0
        while k < nsamp:
            r = np.sqrt(s[0] ** 2 + s[1] ** 2 + s[2] ** 2)
            if r < 1e-4 or r > 1e4:
                break
            dt = eta * r ** 1.5
            # RK4
            y0 = s.copy()
            kk = np.zeros((4, 6))
            for st in range(4):
                if st == 0:
                    yy = y0
                elif st < 3:
                    yy = y0 + 0.5 * dt * kk[st - 1]
                else:
                    yy = y0 + dt * kk[2]
                if newton:
                    d3 = (yy[0] ** 2 + yy[1] ** 2 + yy[2] ** 2) ** 1.5
                    ax = -yy[0] / d3; ay = -yy[1] / d3; az = -yy[2] / d3
                else:
                    d3 = (yy[0] ** 2 / q2 + yy[1] ** 2 + yy[2] ** 2) ** 1.5
                    ax = -A * yy[0] / q2 / d3; ay = -A * yy[1] / d3; az = -A * yy[2] / d3
                kk[st, 0] = yy[3]; kk[st, 1] = yy[4]; kk[st, 2] = yy[5]
                kk[st, 3] = ax; kk[st, 4] = ay; kk[st, 5] = az
            s = y0 + dt * (kk[0] + 2 * kk[1] + 2 * kk[2] + kk[3]) / 6.0
            t += dt
            if t >= tn:
                for c in range(3):
                    OX[i, k, c] = s[c]; OV[i, k, c] = s[3 + c]
                k += 1; tn += dts[i]
        cnt[i] = k
    return OX, OV, cnt

def run(newton, N=60000, seed=5):
    rng = np.random.default_rng(seed)
    a = np.exp(rng.uniform(np.log(0.05), np.log(30.0), N))
    e = 0.98 * np.sqrt(rng.uniform(0, 1, N))
    geff = 1.0 if newton else A * (1 + (np.sqrt(q2) - 1) / 3)
    vc = np.sqrt(geff / a)
    rh = rng.normal(size=(N, 3)); rh /= np.linalg.norm(rh, axis=1)[:, None]
    tmp = rng.normal(size=(N, 3)); th = tmp - np.sum(tmp * rh, axis=1)[:, None] * rh; th /= np.linalg.norm(th, axis=1)[:, None]
    vdir = np.sqrt(1 - e ** 2)[:, None] * th + (rng.choice([-1.0, 1.0], N) * e)[:, None] * rh
    P = 2 * np.pi * a ** 1.5 / np.sqrt(geff)
    t0 = time.time()
    OX, OV, cnt = integ(a[:, None] * rh, vc[:, None] * vdir, 20 * P * rng.uniform(0.8, 1.2, N), 2.618 * P, 16, 0.02, A, q2, newton)
    obs = observe(OX, OV, cnt, np.random.default_rng(1), n_los=4)
    s, vt, mu_s, mu_n = obs[:, 0], obs[:, 1], obs[:, 2], obs[:, 3]
    X = mu_s ** 2 - (1 - mu_n ** 2) / 2
    m = (s > 0.2) & (s < 8)
    lv = np.log(vt[m]); xc = X[m] - X[m].mean()
    print(f"{'Newton' if newton else 'AQUAL '}: {time.time()-t0:.0f} s, <X> = {X[m].mean():+.5f}, median vtilde = {np.median(vt[m]):.4f}, "
          f"slope b = {np.sum(xc*(lv-lv.mean()))/np.sum(xc**2):+.4f}")

run(True); run(False)
