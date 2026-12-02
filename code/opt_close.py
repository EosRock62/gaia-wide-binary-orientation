"""
Optical pairs: exploratory analysis of the close pairs (written after opt_analyse.py had been run; not part of the
pre-specified analysis).  For the optical pairs with 2" <= theta < 15" and for the binaries the position angles phi
(from Galactic north) are analysed pair by pair with the model

    E[cos 2 phi] = c s cos 2 phi_scan + a(beta) cos 2 chi + (3/2) Q_g cos^2 b,
    E[sin 2 phi] = c s sin 2 phi_scan + a(beta) sin 2 chi,

where Q_g is the alignment with the Galactic plane (Q_zz of a tensor Q = Q_g diag(-1/2, -1/2, 1)), chi the position
angle of the ecliptic meridian at the position of the pair and a(beta) an alignment with it (one amplitude per bin of
ecliptic latitude), and (s, phi_scan) the strength and the axis of the quadrupole of the Gaia scan directions at the
position of the pair (columns scan_direction_strength_k2 and scan_direction_mean_k2 of gaiadr3.gaia_source, taken from
the nearest star of a reference subset downloaded with gaia_scan_download.py).  The terms are fitted alone and jointly.
In addition: the fourth harmonic of the position angles relative to the ecliptic meridian at low ecliptic latitude
(Gaia scans there in two directions, about 45 degrees on either side of the meridian), histograms of the position
angles, and the Galactic term in sub-samples (direction of the inner Galaxy, magnitude difference, latitude).

Usage: python3 opt_close.py <table_dir> <ind_pairs.npz> <output.json> [scan_dir]
Without <scan_dir> the terms with the scan directions are omitted.
"""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opt_lib as O
from opt_run import load_table, NSIG, DEPTH, DV0
from ind_lib import AG
from wbpa import geometry, tangent_basis, lb2vec

T, pairfile, outfile = sys.argv[1], sys.argv[2], sys.argv[3]
scan_dir = sys.argv[4] if len(sys.argv) > 4 else None
EPS = np.radians(23.4392911)
ECL = AG @ np.array([0.0, -np.sin(EPS), np.cos(EPS)])                 # north ecliptic pole, Galactic Cartesian
NCP = AG @ np.array([0.0, 0.0, 1.0])                                  # north celestial pole, Galactic Cartesian
BETA_EDGES = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 90.0001])
NBETA = BETA_EDGES.size - 1


def axis2(u, e_n, e_e):
    """cos and sin of twice the position angle of the direction u (need not be tangent or normalised)."""
    un = np.sum(u * e_n, axis=1); ue = np.sum(u * e_e, axis=1); r2 = un ** 2 + ue ** 2
    return (un ** 2 - ue ** 2) / r2, 2 * un * ue / r2


class ScanField:
    """Quadrupole of the scan directions (k = 2) from a reference subset of Gaia DR3 sources."""

    def __init__(self, directory):
        from scipy.spatial import cKDTree
        files = sorted(glob.glob(os.path.join(directory, "scan_*.npz")))
        l = np.concatenate([np.load(f)["l"] for f in files]); b = np.concatenate([np.load(f)["b"] for f in files])
        s = np.concatenate([np.load(f)["s2"] for f in files]).astype(float); m = np.radians(np.concatenate([np.load(f)["m2"] for f in files]).astype(float))
        ok = np.isfinite(s) & np.isfinite(m)
        n = lb2vec(l[ok], b[ok]); self.s = s[ok]; m = m[ok]
        east = np.cross(NCP[None, :], n); east /= np.linalg.norm(east, axis=1)[:, None]      # local equatorial east and north
        north = np.cross(n, east)
        self.u = np.cos(m)[:, None] * north + np.sin(m)[:, None] * east                    # scan axis: position angle from north through east
        self.n = n
        self.tree = cKDTree(n)
        self.files = len(files); self.size = int(ok.sum()); self.dropped = int((~ok).sum())

    def at(self, nm, e_n, e_e):
        d, k = self.tree.query(nm)
        c, s_ = axis2(self.u[k], e_n, e_e)
        return self.s[k], c, s_, np.degrees(2 * np.arcsin(0.5 * d))

    def self_check(self):
        """Mean scan quadrupole relative to the ecliptic meridian, by ecliptic latitude (reference stars themselves)."""
        e_n, e_e = tangent_basis(self.n)
        c, s_ = axis2(self.u, e_n, e_e)
        sb = self.n @ ECL
        cc, sc = axis2(ECL[None, :] - sb[:, None] * self.n, e_n, e_e)
        beta = np.degrees(np.arcsin(np.clip(np.abs(sb), 0, 1)))
        ib = np.clip(np.searchsorted(BETA_EDGES, beta, side="right") - 1, 0, NBETA - 1)
        v = self.s * (c * cc + s_ * sc)
        by_beta = [[float(BETA_EDGES[m]), float(min(BETA_EDGES[m + 1], 90.0)), int((ib == m).sum()), float(v[ib == m].mean()), float(self.s[ib == m].mean())] for m in range(NBETA)]
        # mean scan axis in the Galactic frame towards the inner Galaxy at low latitude
        lon = np.degrees(np.arctan2(self.n[:, 1], self.n[:, 0])) % 360.0; lat = np.degrees(np.arcsin(self.n[:, 2]))
        m = ((lon < 45.0) | (lon > 315.0)) & (np.abs(lat) < 15.0)
        zc, zs = float(np.mean(self.s[m] * c[m])), float(np.mean(self.s[m] * s_[m]))
        inner = dict(n=int(m.sum()), axis_from_galactic_north_deg=float((0.5 * np.degrees(np.arctan2(zs, zc))) % 180.0), mean_quadrupole=float(np.hypot(zc, zs)),
                     mean_strength=float(self.s[m].mean()))
        return by_beta, inner


def lsq(cols_c, cols_s, c2, s2):
    """Least squares for the two equations per pair; Var(cos 2phi) = Var(sin 2phi) = 1/2."""
    Xc = np.column_stack(cols_c); Xs = np.column_stack(cols_s)
    F = Xc.T @ Xc + Xs.T @ Xs
    p = np.linalg.solve(F, Xc.T @ c2 + Xs.T @ s2)
    return p, 0.5 * np.linalg.inv(F)


def val(p, C, k):
    return [float(p[k]), float(np.sqrt(C[k, k]))]


def txt(v):
    return f"{v[0]:+.5f} +/- {v[1]:.5f} ({v[0]/v[1]:+.1f} sigma)"


def analyse(label, l1, b1, l2, b2, dG, scan):
    nm, sh, _ = geometry(l1, b1, l2, b2)
    e_n, e_e = tangent_basis(nm)
    c2, s2 = axis2(sh, e_n, e_e)
    sb = nm @ ECL
    cc, sc = axis2(ECL[None, :] - sb[:, None] * nm, e_n, e_e)
    beta = np.degrees(np.arcsin(np.clip(np.abs(sb), 0, 1))); g = 1.5 * (1.0 - nm[:, 2] ** 2)
    n = c2.size; zero = np.zeros(n)
    ib = np.clip(np.searchsorted(BETA_EDGES, beta, side="right") - 1, 0, NBETA - 1)
    use = [m for m in range(NBETA) if (ib == m).sum() >= 50]
    ec = [(ib == m) * cc for m in use]; es = [(ib == m) * sc for m in use]
    r = dict(label=label, n=int(n))
    cpsi = c2 * cc + s2 * sc
    r["ecl_all"] = [float(cpsi.mean()), float(np.sqrt(0.5 / n))]
    r["ecl_by_beta"] = [[float(BETA_EDGES[m]), float(min(BETA_EDGES[m + 1], 90.0)), int((ib == m).sum()), float(cpsi[ib == m].mean()), float(np.sqrt(0.5 / (ib == m).sum()))] for m in use]
    p, C = lsq([g], [zero], c2, s2); r["gal_alone"] = val(p, C, 0)
    p, C = lsq(ec + [g], es + [zero], c2, s2); r["gal_with_ecl"] = val(p, C, len(use))
    print(f"  {label}  (N = {n})")
    print(f"     alignment with the ecliptic meridian, <cos 2(phi - chi)> = {txt(r['ecl_all'])}")
    print("        by |beta|: " + ";  ".join(f"{x[0]:.0f}-{x[1]:.0f} deg: {x[3]:+.4f} +/- {x[4]:.4f}" for x in r["ecl_by_beta"]))
    print(f"     Galactic plane alone:                                   Q_g = {txt(r['gal_alone'])}")
    print(f"     Galactic plane with a(beta):                            Q_g = {txt(r['gal_with_ecl'])}")
    # fourth harmonic and histogram relative to the ecliptic meridian, |beta| < 20 deg
    psi2c, psi2s = c2 * cc + s2 * sc, s2 * cc - c2 * sc
    low = beta < 20.0
    c4 = psi2c[low] ** 2 - psi2s[low] ** 2
    r["cos4_low_beta"] = [float(c4.mean()), float(np.sqrt(0.5 / low.sum())), int(low.sum())]
    psi = (0.5 * np.degrees(np.arctan2(psi2s, psi2c))) % 180.0
    h = np.histogram(psi[low], bins=12, range=(0.0, 180.0))[0]
    r["hist_ecl_low_beta"] = h.tolist(); r["hist_ecl_chi2"] = float(np.sum((h - low.sum() / 12.0) ** 2 / (low.sum() / 12.0)))
    inner = (l1 < 45.0) | (l1 > 315.0)
    phi = (0.5 * np.degrees(np.arctan2(s2, c2))) % 180.0
    m = inner & (np.abs(b1) < 15.0)
    r["hist_gal_inner"] = np.histogram(phi[m], bins=12, range=(0.0, 180.0))[0].tolist()

    def qg(m):
        w = g[m]
        return [float(np.sum(w * c2[m]) / np.sum(w * w)), float(np.sqrt(0.5 / np.sum(w * w))), int(m.sum())]

    babs = np.abs(b1)
    r["gal_inner"] = qg(inner); r["gal_elsewhere"] = qg(~inner)
    r["gal_by_dG"] = [["<1"] + qg(dG < 1.0), ["1-3"] + qg((dG >= 1.0) & (dG < 3.0)), [">=3"] + qg(dG >= 3.0)]
    r["gal_by_b"] = [["<15"] + qg(babs < 15.0), ["15-30"] + qg((babs >= 15.0) & (babs < 30.0)), [">=30"] + qg(babs >= 30.0)]
    print(f"     fourth harmonic <cos 4(phi - chi)> for |beta| < 20 deg:  {txt(r['cos4_low_beta'][:2])}   (N = {low.sum()})")
    print("        position angle from the ecliptic meridian, |beta| < 20 deg, 12 bins of 15 deg, deviation from uniform in per cent: "
          + " ".join(f"{100 * (x * 12.0 / low.sum() - 1):+.1f}" for x in h) + f"   (chi^2 = {r['hist_ecl_chi2']:.1f}, 11 d.o.f.)")
    print("        position angle from Galactic north, |l| < 45 deg and |b| < 15 deg, same bins:                                   "
          + " ".join(f"{100 * (x * 12.0 / max(m.sum(), 1) - 1):+.1f}" for x in r["hist_gal_inner"]) + f"   (N = {m.sum()})")
    print(f"     Q_g towards the inner Galaxy (|l| < 45 deg): {txt(r['gal_inner'][:2])};  elsewhere: {txt(r['gal_elsewhere'][:2])}")
    print("     Q_g by magnitude difference: " + ";  ".join(f"dG {x[0]}: {x[1]:+.4f} +/- {x[2]:.4f}" for x in r["gal_by_dG"]))
    print("     Q_g by latitude:             " + ";  ".join(f"|b| {x[0]}: {x[1]:+.4f} +/- {x[2]:.4f}" for x in r["gal_by_b"]))
    if scan is not None:
        s, kc, ks, dist = scan.at(nm, e_n, e_e)
        xc, xs = s * kc, s * ks
        r["scan_strength_mean"] = float(s.mean()); r["scan_reference_distance_deg"] = [float(np.median(dist)), float(np.percentile(dist, 95))]
        p, C = lsq([xc], [xs], c2, s2); r["scan_alone"] = val(p, C, 0)
        p, C = lsq([xc, g], [xs, zero], c2, s2); r["scan_joint"] = dict(c=val(p, C, 0), q_gal=val(p, C, 1), corr=float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])))
        p, C = lsq([xc] + ec + [g], [xs] + es + [zero], c2, s2); k = len(use) + 1
        r["scan_ecl_joint"] = dict(c=val(p, C, 0), q_gal=val(p, C, k), a=[[r["ecl_by_beta"][i][0], r["ecl_by_beta"][i][1]] + val(p, C, 1 + i) for i in range(len(use))])
        # what the fitted scan term alone would contribute to a fit of the Galactic term
        p0 = r["scan_alone"][0]
        proj = float(np.sum(g * p0 * xc) / np.sum(g * g))
        r["scan_projection_on_gal"] = proj
        print(f"     scan directions alone:                                    c = {txt(r['scan_alone'])}   [mean strength {s.mean():.3f}; reference star at {np.median(dist)*60:.1f}' (median)]")
        j = r["scan_joint"]
        print(f"     scan directions and Galactic plane:                       c = {txt(j['c'])};  Q_g = {txt(j['q_gal'])};  correlation {j['corr']:+.2f}")
        j = r["scan_ecl_joint"]
        print(f"     scan directions, a(beta) and Galactic plane:              c = {txt(j['c'])};  Q_g = {txt(j['q_gal'])}")
        print(f"     Q_g expected from the scan term alone (projection):     {proj:+.5f}")
    return r


out = dict(beta_edges=BETA_EDGES.tolist())
print("Exploratory: position angles of close optical pairs and of the binaries in the Galactic, ecliptic and scan frames")
scan = None
if scan_dir:
    scan = ScanField(scan_dir)
    chk, inner = scan.self_check()
    out["scan_reference"] = dict(files=scan.files, n=scan.size, without_values=scan.dropped, by_beta=chk, inner_galaxy=inner)
    print(f"scan directions: {scan.size} reference stars from {scan.files} files ({scan.dropped} without values)")
    print("   mean of strength x cos 2(scan axis - ecliptic meridian) by |beta|: " + ";  ".join(f"{x[0]:.0f}-{x[1]:.0f} deg: {x[3]:+.3f}" for x in chk))
    print(f"   |l| < 45 deg, |b| < 15 deg ({inner['n']} reference stars): mean scan axis {inner['axis_from_galactic_north_deg']:.1f} deg from Galactic north,"
          f" mean quadrupole {inner['mean_quadrupole']:.3f} (mean strength {inner['mean_strength']:.3f})")
t = load_table(T); n = t["n"]
cap = 4_000_000
oi = np.empty(cap, np.int64); oj = np.empty(cap, np.int64); oth = np.empty(cap)
acc = np.zeros((O.N_CELL, O.NQ))
k = O.core(np.arange(n, dtype=np.int64), 0, n, t["l"], t["b"], t["start"], t["nl"], t["off"], t["hb"], t["P"], t["E"], t["G"], t["MUL"], t["MUB"], t["EM"],
           2.0, 15.0, NSIG, DEPTH, DV0, False, acc, oi, oj, oth)
assert k <= cap
oi, oj, oth = oi[:k], oj[:k], oth[:k]
l = np.asarray(t["l"]); b = np.asarray(t["b"]); G = np.asarray(t["G"])
print(f"optical pairs with 2\" <= theta < 15\": {k}")
out["optical"] = []
for lo, hi in [(2.0, 4.0), (4.0, 8.0), (2.0, 8.0), (8.0, 15.0)]:
    m = (oth >= lo) & (oth < hi)
    r = analyse(f"optical pairs, theta {lo:.0f}-{hi:.0f}\"", l[oi[m]], b[oi[m]], l[oj[m]], b[oj[m]], (G[oj[m]] - G[oi[m]]).astype(float), scan)
    r["range"] = [lo, hi]
    out["optical"].append(r)
del l, b, G
d = np.load(pairfile)
out["binaries"] = []
wide = d["sel"] & (d["s"] >= 10000)
for lab, m in [("binaries, 10-80 kAU", wide), ("binaries, 2-10 kAU", d["sel"] & (d["s"] < 10000)),
               ("binaries, 10-80 kAU, theta >= 15\"", wide & (d["th"] >= 15.0)), ("binaries, 10-80 kAU, theta >= 30\"", wide & (d["th"] >= 30.0))]:
    out["binaries"].append(analyse(lab, d["l1"][m], d["b1"][m], d["l2"][m], d["b2"][m], (d["G2"][m] - d["G1"][m]).astype(float), scan))
json.dump(out, open(outfile, "w"), indent=1)
