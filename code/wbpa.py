"""
Orientation test of wide binaries: quadrupole of the projected separation directions relative to Galactic axes.

    X_k = (s.e_k)^2 - (1 - (n.e_k)^2)/2

has zero expectation for isotropic position angles at every position on the sky (s: unit separation vector on the
sky, n: line of sight, e_k: axis; all in Galactic Cartesian coordinates, x towards the Galactic centre, y along
Galactic rotation, z towards the north Galactic pole).
"""
import numpy as np

# Prediction template eps0(x), x = s/r_M  (QUMOND, simple interpolating function, g_e = 1.785 a0, log-uniform orbit
# sizes, thermal eccentricities; mean of three simulation variants).  Frozen with the analysis plan of 22 Nov 2026.
T_EDGES = np.array([0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.2, 4.0, 5.5, 8.0])
T_EPS = np.array([0.0018, 0.0037, 0.0067, 0.0092, 0.0119, 0.0142, 0.0152, 0.0148, 0.0161, 0.0163])

def eps0(x):
    x = np.asarray(x, float)
    idx = np.searchsorted(T_EDGES, x, side="right") - 1
    out = np.zeros_like(x)
    ok = (idx >= 0) & (idx < T_EPS.size)
    out[ok] = T_EPS[idx[ok]]
    return out

def lb2vec(l, b):
    l = np.radians(l); b = np.radians(b)
    return np.column_stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])

def geometry(l1, b1, l2, b2):
    n1 = lb2vec(l1, b1); n2 = lb2vec(l2, b2)
    nm = n1 + n2; nm /= np.linalg.norm(nm, axis=1)[:, None]
    dv = n2 - n1
    sp = dv - np.sum(dv * nm, axis=1)[:, None] * nm
    th = np.linalg.norm(sp, axis=1)
    return nm, sp / th[:, None], th

def X_axis(nm, shat, axis):
    """X for an arbitrary axis (unit vector, Galactic Cartesian)."""
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    mu_s = shat @ axis; mu_n = nm @ axis
    return mu_s ** 2 - (1.0 - mu_n ** 2) / 2.0, mu_n

def mean_X(nm, shat, axis, w=None):
    X, mu_n = X_axis(nm, shat, axis)
    var = (1.0 - mu_n ** 2) ** 2 / 8.0
    if w is None:
        return X.mean(), np.sqrt(var.sum()) / X.size
    return np.sum(w * X) / np.sum(w), np.sqrt(np.sum(w * w * var)) / np.sum(w)

def amplitude(nm, shat, x, axis):
    """Amplitude A relative to the template: A = 1 QUMOND (minimum prediction), A = 0 Newton."""
    X, mu_n = X_axis(nm, shat, axis)
    e = eps0(x)
    h = (15.0 / 8.0) * (1.0 - mu_n ** 2) ** 2
    var = (1.0 - mu_n ** 2) ** 2 / 8.0
    den = np.sum(e * e * h)
    A = np.sum(e * X) / den
    sig = np.sqrt(np.sum(e * e * var)) / den
    return A, sig

def bootstrap_amp(nm, shat, x, axis, nboot=300, seed=1):
    rng = np.random.default_rng(seed)
    n = x.size
    out = np.empty(nboot)
    X, mu_n = X_axis(nm, shat, axis)
    e = eps0(x); h = (15.0 / 8.0) * (1.0 - mu_n ** 2) ** 2
    num = e * X; den = e * e * h
    for i in range(nboot):
        j = rng.integers(0, n, n)
        out[i] = num[j].sum() / den[j].sum()
    return out.std()

AX = {"x (Galactic centre)": (1, 0, 0), "y (rotation)": (0, 1, 0), "z (north Galactic pole)": (0, 0, 1)}
SBINS = [(0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 8.0)]


# ---------------- quadrupole tensor fit (5 free components, no axis prescribed) ----------------
_B = np.zeros((5, 3, 3))
_B[0] = np.diag([1.0, 0.0, -1.0])            # Q_xx
_B[1] = np.diag([0.0, 1.0, -1.0])            # Q_yy
_B[2][0, 1] = _B[2][1, 0] = 1.0              # Q_xy
_B[3][0, 2] = _B[3][2, 0] = 1.0              # Q_xz
_B[4][1, 2] = _B[4][2, 1] = 1.0              # Q_yz

def tangent_basis(nm):
    z = np.array([0.0, 0.0, 1.0])
    e_e = np.cross(z, nm); e_e /= np.linalg.norm(e_e, axis=1)[:, None]
    e_n = np.cross(nm, e_e)
    return e_n, e_e

def quad_fit(nm, shat, w=None):
    """Least-squares fit of the orientation quadrupole Q (traceless, symmetric).
    Model: E[cos 2phi] = w * (e_n^T Q e_n - e_e^T Q e_e),  E[sin 2phi] = w * 2 e_n^T Q e_e."""
    e_n, e_e = tangent_basis(nm)
    cn = np.sum(shat * e_n, axis=1); ce = np.sum(shat * e_e, axis=1)
    Qs = cn ** 2 - ce ** 2; Us = 2 * cn * ce
    if w is None:
        w = np.ones(nm.shape[0])
    M1 = np.empty((nm.shape[0], 5)); M2 = np.empty((nm.shape[0], 5))
    for j in range(5):
        Bn = e_n @ _B[j]; Be = e_e @ _B[j]
        M1[:, j] = np.sum(Bn * e_n, axis=1) - np.sum(Be * e_e, axis=1)
        M2[:, j] = 2 * np.sum(Bn * e_e, axis=1)
    M1 *= w[:, None]; M2 *= w[:, None]
    F = M1.T @ M1 + M2.T @ M2
    rhs = M1.T @ Qs + M2.T @ Us
    q = np.linalg.solve(F, rhs)
    cov = 0.5 * np.linalg.inv(F)
    Q = sum(q[j] * _B[j] for j in range(5))
    chi2 = float(q @ np.linalg.solve(cov, q))
    ev, evec = np.linalg.eigh(Q)
    return dict(q=q, cov=cov, Q=Q, chi2=chi2, eigval=ev, eigvec=evec)

def vec2lb(v):
    v = v / np.linalg.norm(v)
    return float(np.degrees(np.arctan2(v[1], v[0])) % 360), float(np.degrees(np.arcsin(v[2])))

W_REF = 0.016      # normalisation of the weights: w = eps0(x)/W_REF  -> QUMOND expectation Q_xx = +0.04, Q_yy = Q_zz = -0.02
