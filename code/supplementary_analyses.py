"""
Supplementary analyses of the alignment of wide binaries with the Galactic plane (all exploratory or post hoc, no
pre-specified tests).  The script collects the calculations behind the numbers quoted in the paper, so that each of
them can be recomputed from a file.

Usage: python3 -I supplementary_analyses.py <wb_prepared.npz> <wb_vel.npz> <shariat_5kpc_clean.fits> <mamajek.txt> <output.json>

Z0 pair counts of the main sample in fine separation bins
Z1 discovery sample by physical separation                  Z5 dependence on separation and mass (regression)
Z2 replication, overlap, full catalogue out to 5 kpc        Z6 spin artefact at small angular separations
Z3 axes of the Gaia scanning pattern                        Z7 illustrative fraction "rather parallel to the plane"
Z4 null test with randomly rotated separation vectors       Z8 dependence on the minimum angular separation
"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, numpy as np
from astropy.io import fits
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *
from wbspin import spin_dipole
from velgeom import pair_geometry, AG

prep_f, vel_f, shar_f, mam_f, out_f = sys.argv[1:6]
res = {}

def qz(nm, shat, sel):
    """Q_zz and Q_xx - Q_yy with formal errors from the free quadrupole fit (5 components)."""
    qf = quad_fit(nm[sel], shat[sel]); q, C = qf["q"], qf["cov"]
    b = np.array([-1, -1, 0, 0, 0.0]); a = np.array([1, -1, 0, 0, 0.0])
    return [int(sel.sum()), float(b @ q), float(np.sqrt(b @ C @ b)), float(a @ q), float(np.sqrt(a @ C @ a))]

def axis_min(nm, shat, sel):
    qf = quad_fit(nm[sel], shat[sel]); k = int(np.argmin(qf["eigval"])); l, b = vec2lb(qf["eigvec"][:, k])
    return dict(eigval=float(qf["eigval"][k]), l=l, b=b, chi2=float(qf["chi2"]), eig_all=[float(v) for v in qf["eigval"]])

def fmt(r):
    return f"N = {r[0]:7d}   Q_zz = {r[1]:+.4f} ± {r[2]:.4f} ({r[1]/r[2]:+.1f} sigma)   Q_xx-Q_yy = {r[3]:+.4f} ± {r[4]:.4f}"

# ---------------- discovery catalogue (El-Badry, Rix & Heintz 2021; out to 1 kpc) ----------------
p = np.load(prep_f); v = np.load(vel_f)
x, R, th, dist, s_au, mt = p["x"], p["R"], p["theta_arcsec"], p["dist"], p["s_au"], p["mtot"]
nm, shat = p["nm"].astype(float), p["shat"].astype(float)
id1, id2 = p["id1"], p["id2"]
base0 = (R < 0.1) & (th >= 8.0)
D = base0 & (s_au >= 1e4) & (s_au < 8e4)

# Z0: number of pairs of the main sample S1 in the fine separation bins of the simulation profiles
# (needed to weight the prediction variants with the separation distribution of the data)
FEIN = [0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.2, 4.0, 5.5, 8.0]
S1 = base0 & (x >= 0.1) & (x < 8.0)
res["Z0"] = dict(edges=FEIN, n=[int(np.sum(S1 & (x >= lo) & (x < hi))) for lo, hi in zip(FEIN[:-1], FEIN[1:])])
print("=== Z0 main sample S1: pairs per fine separation bin (s/r_M) ===")
print("  " + "  ".join(f"{lo}-{hi}: {n_}" for lo, hi, n_ in zip(FEIN[:-1], FEIN[1:], res["Z0"]["n"])))
print()
print("=== Z1 discovery sample (El-Badry et al. 2021): R < 0.1, angular separation >= 8\" ===")
res["Z1"] = {}
for lo, hi in [(2, 10), (10, 80), (10, 20), (20, 80), (7, 10)]:
    r = qz(nm, shat, base0 & (s_au >= lo * 1e3) & (s_au < hi * 1e3)); res["Z1"][f"s{lo}-{hi}"] = r
    print(f"  s {lo:2d}-{hi:2d} kAU: {fmt(r)}")
ax = axis_min(nm, shat, D); res["Z1"]["axis_10-80"] = ax
print(f"  s 10-80 kAU: smallest eigenvalue {ax['eigval']:+.4f} at (l,b) = ({ax['l']:.0f}, {ax['b']:.0f}); chi2 against isotropy = {ax['chi2']:.1f} (5 degrees of freedom)")
print(f"  largest distance in the sample 10-80 kAU: {dist[D].max():.1f} pc")

# ---------------- catalogue out to 5 kpc (Shariat et al.; same search method) ----------------
with fits.open(shar_f, memmap=True) as h:
    t = h[1].data
    d = {c: np.array(t[c], float) for c in ["ra1", "dec1", "ra2", "dec2", "parallax1", "parallax2", "parallax_error1", "parallax_error2",
                                             "R_chance_align", "phot_g_mean_mag1", "phot_g_mean_mag2", "bp_rp1", "bp_rp2"]}
    sid1 = np.array(t["source_id1"]).astype(np.int64); sid2 = np.array(t["source_id2"]).astype(np.int64)
nm5, shat5, th5 = pair_geometry(d["ra1"], d["dec1"], d["ra2"], d["dec2"])
w1 = 1 / d["parallax_error1"] ** 2; w2 = 1 / d["parallax_error2"] ** 2
plx5 = (d["parallax1"] * w1 + d["parallax2"] * w2) / (w1 + w2)
dist5 = 1000.0 / plx5; theta5 = th5 * 206264.806; s5 = theta5 * dist5; R5 = d["R_chance_align"]
base5 = (R5 < 0.1) & (theta5 >= 8.0) & np.isfinite(s5)
W5 = base5 & (s5 >= 1e4) & (s5 < 8e4)
P5 = W5 & (dist5 > 1000.0)                      # replication sample (pre-specified)
I5 = W5 & (dist5 <= 1000.0)

print("\n=== Z2 replication beyond 1 kpc, overlap, full catalogue ===")
res["Z2"] = {}
r = qz(nm5, shat5, P5); res["Z2"]["replication"] = r; print(f"  replication (d > 1 kpc, s 10-80 kAU): {fmt(r)}")
# overlap with the discovery sample: identical star pairs (Gaia source identifiers, order irrelevant)
def pairkey(a, b):
    lo = np.minimum(a, b); hi = np.maximum(a, b)
    return np.char.add(np.char.add(lo.astype(str), "_"), hi.astype(str))
keyD = set(pairkey(id1[D].astype(np.int64), id2[D].astype(np.int64)).tolist())
keyP = pairkey(sid1[P5], sid2[P5])
ov = np.array([k in keyD for k in keyP.tolist()])
starsD = set(id1[D].astype(np.int64).tolist()) | set(id2[D].astype(np.int64).tolist())
ov_star = np.array([(a in starsD) or (b in starsD) for a, b in zip(sid1[P5].tolist(), sid2[P5].tolist())])
res["Z2"]["overlap_pairs"] = int(ov.sum()); res["Z2"]["overlap_any_star"] = int(ov_star.sum())
print(f"  overlap with the discovery sample: {int(ov.sum())} identical pairs; {int(ov_star.sum())} pairs with at least one common star")
# ... and with the complete discovery catalogue (all 1.8 million candidate pairs, without any cut)
keyAll = set(pairkey(id1.astype(np.int64), id2.astype(np.int64)).tolist())
ov_all = np.array([k in keyAll for k in keyP.tolist()])
starsAll = set(id1.astype(np.int64).tolist()) | set(id2.astype(np.int64).tolist())
ov_all_star = np.array([(a in starsAll) or (b in starsAll) for a, b in zip(sid1[P5].tolist(), sid2[P5].tolist())])
res["Z2"]["overlap_pairs_whole_catalogue"] = int(ov_all.sum()); res["Z2"]["overlap_any_star_whole_catalogue"] = int(ov_all_star.sum())
print(f"  overlap with the complete discovery catalogue (no cuts): {int(ov_all.sum())} identical pairs; {int(ov_all_star.sum())} pairs with at least one common star")
ov_star = ov_star | ov_all_star      # for the cross-check all these pairs are removed
idxP = np.where(P5)[0]; P5clean = np.zeros_like(P5); P5clean[idxP[~ov_star]] = True
r = qz(nm5, shat5, P5clean); res["Z2"]["replication_no_overlap"] = r; print(f"  replication without these pairs:      {fmt(r)}")
ax = axis_min(nm5, shat5, P5); res["Z2"]["axis_replication"] = ax
print(f"  replication: smallest eigenvalue {ax['eigval']:+.4f} at (l,b) = ({ax['l']:.0f}, {ax['b']:.0f}); chi2 = {ax['chi2']:.1f}")
r = qz(nm5, shat5, I5); res["Z2"]["inside1kpc_newcat"] = r; print(f"  the same catalogue within 1 kpc:      {fmt(r)}")
r = qz(nm5, shat5, W5); res["Z2"]["all5kpc"] = r; print(f"  full catalogue out to 5 kpc:          {fmt(r)}")
ax = axis_min(nm5, shat5, W5); res["Z2"]["axis_all5kpc"] = ax
print(f"  full catalogue: smallest eigenvalue {ax['eigval']:+.4f} at (l,b) = ({ax['l']:.0f}, {ax['b']:.0f}); chi2 = {ax['chi2']:.1f}")
# how many pairs of the discovery sample are also contained in the new catalogue (within 1 kpc)?
keyI = set(pairkey(sid1[I5], sid2[I5]).tolist())
res["Z2"]["discovery_in_newcat"] = int(len(keyD & keyI)); res["Z2"]["n_discovery"] = int(D.sum()); res["Z2"]["n_inside_newcat"] = int(I5.sum())
print(f"  of {int(D.sum())} pairs of the discovery sample, {len(keyD & keyI)} are also in the new catalogue (there within 1 kpc: {int(I5.sum())} pairs)")
# weighted mean of discovery and replication (independent stars)
rD = res["Z1"]["s10-80"]; rP = res["Z2"]["replication_no_overlap"]
wD, wP = 1 / rD[2] ** 2, 1 / rP[2] ** 2
comb = (wD * rD[1] + wP * rP[1]) / (wD + wP); ecomb = 1 / np.sqrt(wD + wP)
res["Z2"]["weighted_mean_disc_repl"] = [float(comb), float(ecomb)]
res["Z2"]["difference_sigma"] = float((rP[1] - rD[1]) / np.hypot(rD[2], rP[2]))
print(f"  weighted mean of discovery + replication: Q_zz = {comb:+.4f} ± {ecomb:.4f} ({comb/ecomb:+.1f} sigma); difference between the two: {res['Z2']['difference_sigma']:+.2f} sigma")

# ---------------- Z3 axes of the Gaia scanning pattern ----------------
print("\n=== Z3 mean <X> along selected axes (Galactic pole, ecliptic pole, celestial pole) ===")
eps_obl = np.radians(23.4392911)
ax_ecl = AG @ np.array([0.0, -np.sin(eps_obl), np.cos(eps_obl)])      # north ecliptic pole, Galactic Cartesian
ax_cel = AG @ np.array([0.0, 0.0, 1.0])                               # north celestial pole
axes3 = {"Galactic pole": np.array([0.0, 0.0, 1.0]), "ecliptic pole": ax_ecl, "celestial pole": ax_cel}
res["Z3"] = {"ecl_pole_lb": list(vec2lb(ax_ecl)), "cel_pole_lb": list(vec2lb(ax_cel))}
print(f"  ecliptic pole at (l,b) = ({vec2lb(ax_ecl)[0]:.2f}, {vec2lb(ax_ecl)[1]:.2f}); celestial pole at ({vec2lb(ax_cel)[0]:.2f}, {vec2lb(ax_cel)[1]:.2f})")
for lab, (n_, s_, sel) in {"discovery 10-80 kAU": (nm, shat, D), "replication 10-80 kAU": (nm5, shat5, P5), "full catalogue 10-80 kAU": (nm5, shat5, W5),
                           "discovery catalogue 2-10 kAU (control)": (nm, shat, base0 & (s_au >= 2e3) & (s_au < 1e4))}.items():
    row = {}
    for an, a_ in axes3.items():
        m_, e_ = mean_X(n_[sel], s_[sel], a_); row[an] = [float(m_), float(e_)]
    res["Z3"][lab] = row
    print(f"  {lab:40s}: " + "   ".join(f"{an}: {row[an][0]:+.4f} ± {row[an][1]:.4f}" for an in axes3))

# ---------------- Z4 null test: randomly rotated separation vectors at the real sky positions ----------------
print("\n=== Z4 null test: random position angles at the real sky positions (full catalogue 10-80 kAU) ===")
rng = np.random.default_rng(20261122)
nW = nm5[W5]; e_n, e_e = tangent_basis(nW)
allsel = np.ones(nW.shape[0], bool)
vals = []
for it in range(300):
    ph = rng.uniform(0, 2 * np.pi, nW.shape[0])
    sh = np.cos(ph)[:, None] * e_n + np.sin(ph)[:, None] * e_e
    vals.append(qz(nW, sh, allsel)[1])
vals = np.array(vals); meas = res["Z2"]["all5kpc"]
res["Z4"] = dict(n=300, mean=float(vals.mean()), std=float(vals.std(ddof=1)), min=float(vals.min()), max=float(vals.max()),
                 formal=meas[2], measured=meas[1], measured_in_std=float(meas[1] / vals.std(ddof=1)))
print(f"  300 realisations: mean {vals.mean():+.5f}, scatter {vals.std(ddof=1):.5f} (formal error {meas[2]:.5f}), smallest value {vals.min():+.4f}, largest {vals.max():+.4f}")
print(f"  measured value {meas[1]:+.4f} = {meas[1]/vals.std(ddof=1):+.1f} standard deviations")

# ---------------- Z5 regression: Q_zz as a function of separation and mass ----------------
print("\n=== Z5 dependence on separation and mass:  Q_zz = a + b ln(s / 20 kAU) + c ln(M / 1.3 Msun) ===")
def regress(nm_, shat_, s_, m_, sel, label):
    X, mu_n = X_axis(nm_[sel], shat_[sel], (0, 0, 1))
    sin2 = 1.0 - mu_n ** 2
    ok = sin2 > 1e-6
    y = 2.0 * X[ok] / sin2[ok]                      # = cos(2 phi), phi = position angle relative to the projected pole direction
    g = 1.5 * sin2[ok]                              # E[cos 2phi] = (3/2) sin^2(psi) Q_zz for a quadrupole that is rotationally symmetric about z
    Dm = np.column_stack([g, g * np.log(s_[sel][ok] / 2e4), g * np.log(m_[sel][ok] / 1.3)])
    F = Dm.T @ Dm; beta = np.linalg.solve(F, Dm.T @ y); C = 0.5 * np.linalg.inv(F)
    e = np.sqrt(np.diag(C))
    out = dict(n=int(ok.sum()), a=[float(beta[0]), float(e[0])], b=[float(beta[1]), float(e[1])], c=[float(beta[2]), float(e[2])],
               corr_bc=float(C[1, 2] / (e[1] * e[2])))
    # hypotheses: separation only (c = 0); acceleration, i.e. only s/sqrt(M) (c = -b/2); binding energy, i.e. only s/M (c = -b)
    for name, k in (("separation_only", 0.0), ("acceleration", 0.5), ("binding_energy", 1.0)):
        val = beta[2] + k * beta[1]; err = np.sqrt(C[2, 2] + k * k * C[1, 1] + 2 * k * C[1, 2])
        out[name] = [float(val), float(err), float(val / err)]
    print(f"  {label}: N = {out['n']}")
    print(f"     a = {beta[0]:+.4f} ± {e[0]:.4f}   b = {beta[1]:+.4f} ± {e[1]:.4f}   c = {beta[2]:+.4f} ± {e[2]:.4f}   (correlation b,c: {out['corr_bc']:+.2f})")
    print(f"     deviation from 'depends on separation only' (c = 0):               {out['separation_only'][2]:+.1f} sigma")
    print(f"     deviation from 'depends on acceleration only' (c = -b/2):          {out['acceleration'][2]:+.1f} sigma")
    print(f"     deviation from 'depends on binding energy only' (c = -b):          {out['binding_energy'][2]:+.1f} sigma")
    return out
res["Z5"] = {}
res["Z5"]["discovery_7-80"] = regress(nm, shat, s_au, mt, base0 & (s_au >= 7e3) & (s_au < 8e4), "discovery catalogue, s 7-80 kAU")
# masses in the catalogue out to 5 kpc with the same recipe as in prep_data.py
MG, MS = [], []
with open(mam_f) as f:
    lines = f.readlines()
i0 = [i for i, l in enumerate(lines) if l.startswith("#SpT")][0]
hdr = lines[i0].split(); iMG, iM = hdr.index("M_G"), hdr.index("Msun")
for l in lines[i0 + 1:]:
    if l.startswith("#"):
        break
    q_ = l.split()
    try:
        mg_ = float(q_[iMG]); ms_ = float(q_[iM])
    except (ValueError, IndexError):
        continue
    MG.append(mg_); MS.append(ms_)
MG = np.array(MG); MS = np.array(MS); o = np.argsort(MG); MG = MG[o]; MS = MS[o]
keep = np.concatenate([[True], np.diff(MG) > 0]); MG = MG[keep]; MS = MS[keep]
def comp_mass(G, bprp):
    MGc = G + 5 * np.log10(plx5) - 10
    wd = np.isfinite(bprp) & (MGc > 3.25 * bprp + 9.625)
    m = np.interp(MGc, MG, MS); m[wd] = 0.6
    return m
with np.errstate(invalid="ignore", divide="ignore"):
    mt5 = comp_mass(d["phot_g_mean_mag1"], d["bp_rp1"]) + comp_mass(d["phot_g_mean_mag2"], d["bp_rp2"])
sel5 = base5 & (s5 >= 7e3) & (s5 < 8e4) & np.isfinite(mt5)
res["Z5"]["all5kpc_7-80"] = regress(nm5, shat5, s5, mt5, sel5, "full catalogue out to 5 kpc, s 7-80 kAU")
# check of the mass recipe: pairs contained in both catalogues must obtain the same mass
both = np.array([k in keyD for k in pairkey(sid1[I5], sid2[I5]).tolist()])
mapD = dict(zip(pairkey(id1[D].astype(np.int64), id2[D].astype(np.int64)).tolist(), mt[D].tolist()))
kI = pairkey(sid1[I5], sid2[I5]); mI = mt5[I5]
ratio = np.array([mI[i] / mapD[k] for i, k in enumerate(kI.tolist()) if k in mapD])
res["Z5"]["mass_recipe_check"] = dict(n=int(ratio.size), median_ratio=float(np.median(ratio)), max_abs_dev=float(np.max(np.abs(ratio - 1))))
print(f"  check of the mass recipe on {ratio.size} common pairs: median ratio {np.median(ratio):.6f}, largest deviation {np.max(np.abs(ratio-1)):.2e}")

# ---------------- Z6 sense of rotation: Gaia artefact at small angular separations ----------------
print("\n=== Z6 spin dipole along the ecliptic pole and the Galactic pole by angular separation (R < 0.1, transverse motion >= 2 standard errors) ===")
v_perp, e_perp = v["v_perp"], v["e_perp"]
sn = np.abs(v_perp) / e_perp; sigma = np.sign(v_perp)
res["Z6"] = []
for lo, hi in [(0, 2), (2, 4), (4, 8), (8, 20), (20, 1e9)]:
    m = (R < 0.1) & (th >= lo) & (th < hi) & (sn >= 2) & np.isfinite(sn)
    de = spin_dipole(nm[m], sigma[m], ax_ecl); dg = spin_dipole(nm[m], sigma[m], (0, 0, 1))
    # free dipole vector: E[sigma | n] = (1/2) d.n  ->  d = 2 (Sum n n^T)^-1 Sum sigma n ; covariance 4 (Sum n n^T)^-1
    Fm = nm[m].T @ nm[m]; dvec = 2.0 * np.linalg.solve(Fm, nm[m].T @ sigma[m]); Cd = 4.0 * np.linalg.inv(Fm)
    amp = float(np.linalg.norm(dvec)); chi2 = float(dvec @ np.linalg.solve(Cd, dvec))
    ld, bd = vec2lb(-dvec if amp > 0 else np.array([0, 0, 1.0]))          # direction OPPOSITE to the dipole (for comparison with the pole directions)
    sep_ecl = float(np.degrees(np.arccos(np.clip(np.dot(-dvec / amp, ax_ecl), -1, 1))))
    hi_txt = f"{hi:4.0f}" if hi < 1e8 else " inf"
    res["Z6"].append(dict(theta=[lo, hi if hi < 1e8 else None], n=int(m.sum()), d_ecl=[float(de[0]), float(de[1])], d_gal=[float(dg[0]), float(dg[1])],
                          dvec=[float(c) for c in dvec], amp=amp, chi2=chi2, minus_d_lb=[ld, bd], sep_from_ecl_pole_deg=sep_ecl))
    print(f"  angular separation {lo:4.0f}-{hi_txt}\": N = {int(m.sum()):7d}   d(ecliptic pole) = {de[0]:+.4f} ± {de[1]:.4f}   d(Galactic pole) = {dg[0]:+.4f} ± {dg[1]:.4f}"
          f"   | free dipole: modulus {amp:.3f}, chi2(3) = {chi2:.1f}, opposite direction (l,b) = ({ld:.0f}, {bd:.0f}), {sep_ecl:.0f} deg from the north ecliptic pole")

# ---------------- Z7 illustrative fraction ----------------
print("\n=== Z7 fraction of pairs whose separation vector on the sky is closer to the direction of the plane than to its normal (|b| < 30 deg) ===")
def frac_par(nm_, shat_, sel):
    z = np.array([0, 0, 1.0]); zt = z[None, :] - nm_[:, 2:3] * nm_; zt /= np.linalg.norm(zt, axis=1)[:, None]
    cz = np.abs(np.sum(shat_ * zt, axis=1)); bg = np.degrees(np.arcsin(nm_[:, 2]))
    mm = sel & (np.abs(bg) < 30)
    npar = int(np.sum(cz[mm] < np.cos(np.pi / 4))); n = int(mm.sum())
    return [n, npar, n - npar, npar / n, 0.5 / np.sqrt(n), float(np.mean(1 - nm_[mm, 2] ** 2))]
res["Z7"] = {}
for lab, (n_, s_, sel) in {"discovery 10-80 kAU": (nm, shat, D), "replication 10-80 kAU": (nm5, shat5, P5), "full catalogue 10-80 kAU": (nm5, shat5, W5),
                           "full catalogue 2-8 kAU (control)": (nm5, shat5, base5 & (s5 >= 2e3) & (s5 < 8e3))}.items():
    r = frac_par(n_, s_, sel); res["Z7"][lab] = r
    print(f"  {lab:36s}: {r[1]} rather parallel, {r[2]} rather perpendicular of {r[0]}  ->  {100*r[3]:.2f} % ± {100*r[4]:.2f} %   (mean cos^2 b = {r[5]:.3f})")

# ---------------- Z8 minimum angular separation ----------------
print("\n=== Z8 discovery sample 10-80 kAU with a stricter minimum angular separation ===")
res["Z8"] = {}
for cut in (8, 12, 20, 40):
    r = qz(nm, shat, (R < 0.1) & (th >= cut) & (s_au >= 1e4) & (s_au < 8e4)); res["Z8"][f"theta>={cut}"] = r
    print(f"  angular separation >= {cut:2d}\": {fmt(r)}")
json.dump(res, open(out_f, "w"), indent=1)
