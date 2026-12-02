"""
Orientation measurement on the independently selected sample (plan of 23 Nov 2026, Section 6).
Run only after `ind_run.py filter` has fixed the retained classes and the injection test has passed.

Usage: python3 ind_analyse.py <work_dir> <prepared_catalogue.npz> <output.json>
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wbpa import geometry, quad_fit

wd, catfile, outfile = sys.argv[1], sys.argv[2], sys.argv[3]
REF, REF_SIG = -0.0104, 0.0016

inj = json.load(open(f"{wd}/injection_result.json"))
if not inj["passed"]:
    raise SystemExit("injection test not passed - no unblinding")

d = np.load(f"{wd}/ind_pairs.npz"); c = np.load(f"{wd}/ind_cross.npz")
nm, sh, _ = geometry(d["l1"], d["b1"], d["l2"], d["b2"])
nmc, shc, _ = geometry(c["l1"], c["b1"], c["l2"], c["b2"])
sel, s = d["sel"], d["s"]; selc, sc = c["sel"], c["s"]
A_Z = np.array([-1, -1, 0, 0, 0.0]); A_XY = np.array([1, -1, 0, 0, 0.0])


def quad(nm_, sh_, m):
    q = quad_fit(nm_[m], sh_[m])
    return (float(A_Z @ q["q"]), float(np.sqrt(A_Z @ q["cov"] @ A_Z))), (float(A_XY @ q["q"]), float(np.sqrt(A_XY @ q["cov"] @ A_XY)))


def measure(lo, hi, extra=None, label=""):
    m = sel & (s >= lo) & (s < hi)
    if extra is not None:
        m &= extra
    mc = selc & (sc >= lo) & (sc < hi)
    n = int(m.sum()); nch = 0.5 * float(mc.sum())
    if extra is not None:
        nch = np.nan                                         # chance estimate only defined for the full class selection
    (qz, sz), (qxy, sxy) = quad(nm, sh, m)
    f = 0.0 if np.isnan(nch) else nch / n
    r = dict(label=label, range_kAU=[lo / 1000, hi / 1000], n=n, n_chance=nch, f_chance=f, qzz_obs=[qz, sz], qzz_corr=[qz / (1 - f), sz / (1 - f)],
             dxy_obs=[qxy, sxy], dxy_corr=[qxy / (1 - f), sxy / (1 - f)])
    return r


def show(r):
    print(f"  {r['label']:34s} N = {r['n']:7d}  chance fraction {r['f_chance']:.3f}   Q_zz = {r['qzz_corr'][0]:+.4f} +/- {r['qzz_corr'][1]:.4f}"
          f" ({r['qzz_corr'][0]/r['qzz_corr'][1]:+.1f} sigma)   Q_xx-Q_yy = {r['dxy_corr'][0]:+.4f} +/- {r['dxy_corr'][1]:.4f}")


out = {}
print("Independent selection: orientation quadrupole (corrected for chance alignments)")
# null test first: cross pairs in the retained classes
out["cross"] = []
for lo, hi in [(10000, 80000), (2000, 10000)]:
    mc = selc & (sc >= lo) & (sc < hi)
    (qz, sz), (qxy, sxy) = quad(nmc, shc, mc)
    out["cross"].append(dict(range_kAU=[lo / 1000, hi / 1000], n=int(mc.sum()), qzz=[qz, sz], dxy=[qxy, sxy]))
    print(f"  cross pairs {lo/1000:.0f}-{hi/1000:.0f} kAU (retained classes) N = {int(mc.sum()):6d}   Q_zz = {qz:+.4f} +/- {sz:.4f} ({qz/sz:+.1f} sigma)"
          f"   Q_xx-Q_yy = {qxy:+.4f} +/- {sxy:.4f} ({qxy/sxy:+.1f} sigma)")
mc = c["kept"] & (sc >= 10000)
(qz, sz), (qxy, sxy) = quad(nmc, shc, mc)
out["cross_all_classes"] = dict(n=int(mc.sum()), qzz=[qz, sz], dxy=[qxy, sxy])
print(f"  cross pairs 10-80 kAU (all classes)        N = {int(mc.sum()):6d}   Q_zz = {qz:+.4f} +/- {sz:.4f} ({qz/sz:+.1f} sigma)   Q_xx-Q_yy = {qxy:+.4f} +/- {sxy:.4f}")

prim = measure(10000, 80000, label="PRIMARY 10-80 kAU")
cr = out["cross"][0]
if abs(cr["qzz"][0]) > 2.5 * cr["qzz"][1]:                    # plan: subtract a significant quadrupole of the chance pairs
    f = prim["f_chance"]
    prim["qzz_corr"] = [(prim["qzz_obs"][0] - f * cr["qzz"][0]) / (1 - f), float(np.hypot(prim["qzz_obs"][1], f * cr["qzz"][1]) / (1 - f))]
    prim["cross_subtracted"] = True
show(prim); out["primary"] = prim
q, sg = prim["qzz_corr"]
dist = abs(q - REF) / np.hypot(sg, REF_SIG)
if q < 0 and abs(q) >= 3 * sg and dist <= 2.5:
    verdict = "confirmed"
elif abs(q) < 2 * sg and dist > 2.5:
    verdict = "not confirmed"
else:
    verdict = "undecided"
out["decision"] = dict(verdict=verdict, significance=abs(q) / sg, distance_from_reference_sigma=float(dist), reference=[REF, REF_SIG])
print(f"  decision rule: Q_zz/sigma = {q/sg:+.2f}; distance from {REF} +/- {REF_SIG}: {dist:.2f} sigma  ->  {verdict.upper()}")

print("secondary quantities")
out["control"] = measure(2000, 10000, label="control 2-10 kAU"); show(out["control"])
out["bins"] = []
for lo, hi in [(10000, 20000), (20000, 40000), (40000, 80000), (2000, 5000), (5000, 10000)]:
    r = measure(lo, hi, label=f"{lo/1000:.0f}-{hi/1000:.0f} kAU"); show(r); out["bins"].append(r)

# overlap with the published catalogue
cat = np.load(catfile)
uid = np.unique(np.concatenate([cat["id1"], cat["id2"]]))


def pair_key(a, b):
    """Exact key of an unordered pair of source identifiers; -1 if a star does not occur in the published catalogue."""
    ia = np.searchsorted(uid, a); ib = np.searchsorted(uid, b)
    ia = np.minimum(ia, uid.size - 1); ib = np.minimum(ib, uid.size - 1)
    ok = (uid[ia] == a) & (uid[ib] == b)
    k = np.minimum(ia, ib).astype(np.int64) * uid.size + np.maximum(ia, ib)
    return np.where(ok, k, -1)


key_cat = pair_key(cat["id1"], cat["id2"]); key_new = pair_key(d["id1"], d["id2"])
good = cat["R"] < 0.1
in_cat = (key_new >= 0) & np.isin(key_new, key_cat[good]); in_any = (key_new >= 0) & np.isin(key_new, key_cat)
m10 = sel & (s >= 10000)
out["overlap"] = dict(n_new=int(m10.sum()), n_common=int((m10 & in_cat).sum()), n_in_catalogue_any_R=int((m10 & in_any).sum()))
print(f"overlap (10-80 kAU): {int(m10.sum())} pairs, of which {int((m10 & in_cat).sum())} in the published catalogue with R < 0.1"
      f" ({int((m10 & in_any).sum())} with any R)")
catsel = good & (cat["theta_arcsec"] >= 8) & (cat["s_au"] >= 10000) & (cat["s_au"] < 80000) & (cat["dist"] < 1000)
out["overlap"]["n_catalogue_sample"] = int(catsel.sum()); out["overlap"]["n_catalogue_recovered"] = int(np.isin(key_cat[catsel], key_new[m10]).sum())
print(f"published catalogue sample (R < 0.1, theta >= 8\", 10-80 kAU): {int(catsel.sum())} pairs, of which {out['overlap']['n_catalogue_recovered']} are in the new sample")
out["common"] = measure(10000, 80000, extra=in_cat, label="common pairs (obs.)"); show(out["common"])
out["new_only"] = measure(10000, 80000, extra=~in_cat, label="only in new selection (obs.)"); show(out["new_only"])

print("exploratory splits of the 10-80 kAU sample (observed values, no chance correction)")
b1 = d["b1"]; dist_pc = 1000.0 / d["p1"]
out["splits"] = []
for lab, ex in [("sig_dv < 0.2 km/s", d["sg"] < 0.2), ("sig_dv >= 0.2 km/s", d["sg"] >= 0.2), ("d < 400 pc", dist_pc < 400), ("d >= 400 pc", dist_pc >= 400),
                ("|b| < 30 deg", np.abs(b1) < 30), ("|b| >= 30 deg", np.abs(b1) >= 30), ("b > 0", b1 > 0), ("b < 0", b1 < 0)]:
    r = measure(10000, 80000, extra=ex, label=lab); show(r); out["splits"].append(r)
json.dump(out, open(outfile, "w"), indent=1)
