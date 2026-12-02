"""Prediction template: mean orientation statistic <X> and velocity slope as functions of the scaled separation,
from the simulated orbits observed along random lines of sight.
Usage: template.py <tag> [<tag> ...]"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, json
from orbits import observe

def load_obs(tag, seed, n_los=6, beta=0.0):
    d = np.load(_WBO + f"/out/sim_{tag}.npz")
    ok = d["status"] == 0
    rng = np.random.default_rng(seed)
    obs = observe(d["OX"][ok].astype(float), d["OV"][ok].astype(float), d["cnt"][ok], rng, n_los=n_los)
    a = d["a"][ok]
    w = a[obs[:, 6].astype(int)] ** (-beta)
    return obs, w

EDGES = np.array([0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.2, 4.0, 5.5, 8.0])

def profile(obs, w):
    s, vt, mu_s, mu_n = obs[:, 0], obs[:, 1], obs[:, 2], obs[:, 3]
    X = mu_s ** 2 - (1 - mu_n ** 2) / 2
    eps, slope, n = [], [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (s >= lo) & (s < hi)
        ww = w[m]; x = X[m]; lv = np.log(vt[m])
        mx = np.average(x, weights=ww)
        eps.append(mx)
        xc = x - mx; lc = lv - np.average(lv, weights=ww)
        slope.append(np.sum(ww * xc * lc) / np.sum(ww * xc * xc))
        n.append(int(m.sum()))
    return np.array(eps), np.array(slope), np.array(n)

if __name__ == "__main__":
    import sys
    tags = sys.argv[1:]
    res = {}
    for tag in tags:
        for beta in (0.0, 0.8, 1.5):
            obs, w = load_obs(tag, 99, beta=beta)
            eps, slope, n = profile(obs, w)
            res[f"{tag}|beta={beta}"] = dict(eps=eps.tolist(), slope=slope.tolist(), n=n.tolist())
            print(f"{tag:22s} beta={beta}:  eps*1000 = " + " ".join(f"{1000*e:5.1f}" for e in eps))
            print(f"{'':22s}            slope*100 = " + " ".join(f"{100*e:5.1f}" for e in slope))
        # h(psi): <X | mu_n> for s > 1.5
        obs, w = load_obs(tag, 99)
        s, mu_s, mu_n = obs[:, 0], obs[:, 2], obs[:, 3]
        X = mu_s ** 2 - (1 - mu_n ** 2) / 2
        m = (s > 1.5) & (s < 8)
        print("   h(psi) test (s>1.5): <X> in |mu_n| bins / expected prop. to (1-mu_n^2)^2 :")
        tot = X[m].mean() * 15 / 8
        for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0)]:
            mm = m & (np.abs(mu_n) >= lo) & (np.abs(mu_n) < hi)
            mu_c = np.abs(mu_n[mm])
            print(f"     |mu_n| {lo:.1f}-{hi:.1f}: <X>={X[mm].mean():+.5f}  model={tot*np.mean((1-mu_c**2)**2):+.5f}")
        # 3-D quadrupole of the separation direction for r3 > 3
        d = np.load(_WBO + f"/out/sim_{tag}.npz"); ok = d["status"] == 0
        ns = d["OX"].shape[1]; mask = np.arange(ns)[None, :] < d["cnt"][ok][:, None]
        Xs = d["OX"][ok][mask].astype(float); r = np.linalg.norm(Xs, axis=1); mu3 = Xs[:, 0] / r
        for lo, hi in [(0.3, 0.6), (1.0, 1.5), (1.5, 2.5), (3, 30)]:
            mm = (r > lo) & (r < hi)
            a2 = 5 * (np.mean(1.5 * mu3[mm] ** 2 - 0.5))
            print(f"     3D: r in {lo}-{hi}: <mu^2>-1/3 = {np.mean(mu3[mm]**2)-1/3:+.4f}, quadrupole coefficient a = {a2:+.3f}")
    json.dump(dict(edges=EDGES.tolist(), res=res), open(_WBO + "/out/template_profiles_%s.json" % "_".join(tags)[:60], "w"))
