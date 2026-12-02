"""Analysis of the simulations with tides and encounters: orientation quadrupole of the separation vectors, sense of
rotation, gamma slope.  Errors by bootstrap over orbits.  The samples are 'observed' as on the sky (random line of sight)."""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import quad_fit
from wbspin import spin_dipole, gamma_latitude_slope

def load(tag):
    d = np.load(_WBO + f"/out/sim_{tag}.npz")
    ns = d["OX"].shape[1]; cnt = d["cnt"]
    mask = np.arange(ns)[None, :] < cnt[:, None]
    X = d["OX"][mask].astype(float); V = d["OV"][mask].astype(float)
    X[:, 1] *= -1; V[:, 1] *= -1                 # reflection: sense of rotation of the simulation -> real sky
    orb = np.repeat(np.arange(cnt.size), cnt)
    return X, V, orb, d

def observe(X, V, orb, seed, nrep=3):
    X = np.tile(X, (nrep, 1)); V = np.tile(V, (nrep, 1)); orb = np.tile(orb, nrep)
    rng = np.random.default_rng(seed)
    n = rng.normal(size=X.shape); n /= np.linalg.norm(n, axis=1)[:, None]
    sp = X - np.sum(X * n, axis=1)[:, None] * n; vp = V - np.sum(V * n, axis=1)[:, None] * n
    s = np.linalg.norm(sp, axis=1); shat = sp / s[:, None]
    that = np.cross(n, shat)
    v_perp = np.sum(vp * that, axis=1); v_par = np.sum(vp * shat, axis=1)
    vt = np.sqrt(v_perp ** 2 + v_par ** 2) * np.sqrt(s)
    E = 0.5 * np.sum(V * V, axis=1) - 1.0 / np.linalg.norm(X, axis=1)
    return dict(n=n, s=s, shat=shat, sig=np.sign(v_perp), s2g=v_perp ** 2 / (v_perp ** 2 + v_par ** 2), vt=vt, E=E, orb=orb)

def qzz_dxy(n, shat):
    qf = quad_fit(n, shat); q = qf["q"]
    return -(q[0] + q[1]), q[0] - q[1]

def boot_stats(o, sel, nb=40, seed=1):
    idx_all = np.where(sel)[0]
    orb = o["orb"][idx_all]
    order = np.argsort(orb, kind="stable"); idx_all = idx_all[order]; orb = orb[order]
    uo, start, counts = np.unique(orb, return_index=True, return_counts=True)
    rng = np.random.default_rng(seed)
    out = []
    for b in range(nb + 1):
        if b == 0:
            idx = idx_all
        else:
            pick = rng.integers(0, uo.size, uo.size)
            idx = idx_all[np.concatenate([np.arange(start[k], start[k] + counts[k]) for k in pick])]
        qzz, dxy = qzz_dxy(o["n"][idx], o["shat"][idx])
        dz = spin_dipole(o["n"][idx], o["sig"][idx], (0, 0, 1))[0]
        bg = gamma_latitude_slope(o["n"][idx], o["s2g"][idx])[0]
        out.append([qzz, dxy, dz, bg])
    out = np.array(out)
    return out[0], out[1:].std(axis=0), uo.size, idx_all.size

if __name__ == "__main__":
    tag = sys.argv[1]
    X, V, orb, d = load(tag)
    o = observe(X, V, orb, 11)
    st = d["status"]; a = d["a"]
    print(f"== {tag}: binaries {st.size}; bound at the end {int((st==0).sum())}, collision {int((st==1).sum())}, escaped {int((st==2).sum())}")
    for lo, hi in [(1.2, 2.5), (2.5, 5.0), (5.0, 12.0)]:
        m = (a >= lo) & (a < hi)
        print(f"   initial orbit size {lo}-{hi} r_M: remained bound {np.mean(st[m]==0):.2f}, collision {np.mean(st[m]==1):.3f}, escaped {np.mean(st[m]==2):.2f}")
    for label, base in [("bound (E<0)", o["E"] < 0), ("as in the catalogue (vtilde < 2.5)", o["vt"] < 2.5)]:
        print(f" -- selection: {label}")
        for lo, hi in [(1.5, 2.5), (2.5, 4.0), (4.0, 8.0), (2.5, 8.0)]:
            sel = base & (o["s"] >= lo) & (o["s"] < hi)
            val, err, norb, nsmp = boot_stats(o, sel)
            print(f"   x {lo}-{hi}: Q_zz = {val[0]:+.4f} ± {err[0]:.4f}   Q_xx-Q_yy = {val[1]:+.4f} ± {err[1]:.4f}   spin d_z = {val[2]:+.4f} ± {err[2]:.4f}   "
                  f"gamma slope = {val[3]:+.4f} ± {err[3]:.4f}   [{norb} orbits, {nsmp} samples]")
