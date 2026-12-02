"""Expectation for the spin dipole and the gamma-latitude slope from the simulations (simulation axes: Omega along +z_sim;
on the real sky Omega points to the south Galactic pole, hence the reflection).
Usage: sim_spin_pred.py <tag> [<tag> ...]"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbspin import *

def fake_obs(tag, seed, nrep=3):
    d = np.load(_WBO + f"/out/sim_{tag}.npz"); ok = np.where(d["status"] == 0)[0]
    ns = d["OX"].shape[1]; cnt = d["cnt"][ok]
    mask = np.arange(ns)[None, :] < cnt[:, None]
    X = d["OX"][ok][mask].astype(float); V = d["OV"][ok][mask].astype(float)
    X[:, 1] *= -1; V[:, 1] *= -1                      # reflection of y: sense of rotation of the simulation (Omega along +z) -> real sky (Omega along -z)
    orb = np.repeat(np.arange(ok.size), cnt)
    X = np.tile(X, (nrep, 1)); V = np.tile(V, (nrep, 1)); orb = np.tile(orb, nrep)
    rng = np.random.default_rng(seed)
    n = rng.normal(size=X.shape); n /= np.linalg.norm(n, axis=1)[:, None]
    sp = X - np.sum(X * n, axis=1)[:, None] * n; vp = V - np.sum(V * n, axis=1)[:, None] * n
    s = np.linalg.norm(sp, axis=1); shat = sp / s[:, None]
    that = np.cross(n, shat)
    v_perp = np.sum(vp * that, axis=1); v_par = np.sum(vp * shat, axis=1)
    return n, s, np.sign(v_perp), v_perp ** 2 / (v_perp ** 2 + v_par ** 2), orb, ok.size

def boot(tag, lo, hi, nb=30):
    n, s, sig, s2g, orb, norb = fake_obs(tag, 7)
    m = (s >= lo) & (s < hi)
    n, sig, s2g, orb = n[m], sig[m], s2g[m], orb[m]
    order = np.argsort(orb); n, sig, s2g, orb = n[order], sig[order], s2g[order], orb[order]
    uo, start, counts = np.unique(orb, return_index=True, return_counts=True)
    rng = np.random.default_rng(3)
    dz, bz = [], []
    for _ in range(nb):
        pick = rng.integers(0, uo.size, uo.size)
        idx = np.concatenate([np.arange(start[k], start[k] + counts[k]) for k in pick])
        dz.append(spin_dipole(n[idx], sig[idx], (0, 0, 1))[0]); bz.append(gamma_latitude_slope(n[idx], s2g[idx])[0])
    d0 = spin_dipole(n, sig, (0, 0, 1))[0]; b0 = gamma_latitude_slope(n, s2g)[0]
    return d0, np.std(dz), b0, np.std(bz), int(m.sum())

for tag in sys.argv[1:]:
    print(f"== {tag}")
    for lo, hi in [(1.2, 2.5), (2.5, 4.0), (4.0, 8.0), (8.0, 20.0)]:
        d0, sd, b0, sb, nn = boot(tag, lo, hi)
        print(f"  x {lo}-{hi}: spin dipole d_z = {d0:+.4f} ± {sd:.4f} (negative = with the rotation);  gamma slope = {b0:+.4f} ± {sb:.4f}   [{nn} samples]")
