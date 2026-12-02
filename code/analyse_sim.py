"""Statistics of a simulation run: velocity distribution and orientation statistic per separation bin.
Usage: analyse_sim.py <tag>"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, sys, json
from orbits import observe

SBINS = [(0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 8.0)]

def stats(obs, vmax=None, label=""):
    s, vt, mu_s, mu_n = obs[:, 0], obs[:, 1], obs[:, 2], obs[:, 3]
    X = mu_s ** 2 - (1 - mu_n ** 2) / 2.0           # pure position-angle information
    rows = []
    for lo, hi in SBINS:
        m = (s >= lo) & (s < hi)
        if vmax is not None:
            m &= vt < vmax
        if m.sum() < 1000:
            continue
        lv = np.log(vt[m]); x = X[m]
        # Regression ln(vt) = c + b X
        xc = x - x.mean()
        b = np.sum(xc * (lv - lv.mean())) / np.sum(xc ** 2)
        # cleanest geometry: line of sight perpendicular to the field axis
        mc = m & (np.abs(mu_n) < 0.3)
        al = mc & (np.abs(mu_s) > 0.85); pe = mc & (np.abs(mu_s) < 0.35)
        rows.append(dict(sbin=(lo, hi), n=int(m.sum()), mean_lnv=float(lv.mean()), sd_lnv=float(lv.std()),
                         med_v=float(np.median(vt[m])), rms_v=float(np.sqrt(np.mean(vt[m] ** 2))),
                         slope_b=float(b), sdX=float(x.std()), meanX=float(x.mean()),
                         med_aligned=float(np.median(vt[al])), med_perp=float(np.median(vt[pe])),
                         mean_lnv_aligned=float(np.log(vt[al]).mean()), mean_lnv_perp=float(np.log(vt[pe]).mean()),
                         n_al=int(al.sum()), n_pe=int(pe.sum())))
    return rows

def show(rows, title):
    print(title)
    print("  s/r_M bin     N        <ln v>   sd    med v   slope b    <X>(PA anisotropy)    med(aligned)/med(perp.) -1    d<ln v>")
    for r in rows:
        print(f"  {r['sbin'][0]:4.1f}-{r['sbin'][1]:4.1f} {r['n']:9d}  {r['mean_lnv']:+.4f} {r['sd_lnv']:.3f}  {r['med_v']:.4f}  {r['slope_b']:+.4f}   {r['meanX']:+.5f}"
              f"            {r['med_aligned']/r['med_perp']-1:+.4f}                {r['mean_lnv_aligned']-r['mean_lnv_perp']:+.4f}")

if __name__ == "__main__":
    tag = sys.argv[1]
    d = np.load(_WBO + f"/out/sim_{tag}.npz")
    ok = d["status"] == 0
    rng = np.random.default_rng(777)
    obs = observe(d["OX"][ok].astype(float), d["OV"][ok].astype(float), d["cnt"][ok], rng, n_los=4)
    rows = stats(obs)
    show(rows, f"== {tag}: all vtilde ==")
    rows2 = stats(obs, vmax=2.5)
    show(rows2, f"== {tag}: vtilde < 2.5 ==")
    json.dump(dict(all=rows, vmax25=rows2), open(_WBO + f"/out/simstats_{tag}.json", "w"), indent=1)
