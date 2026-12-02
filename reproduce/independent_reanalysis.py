"""
Independent reanalysis: the main numbers of the paper once more, directly from the raw catalogues, with separately
written code.

Differences from the main analysis (wbpa.py, prep_data.py):
  - position angles by spherical trigonometry from Galactic longitude and latitude instead of vectors;
  - angular separation by the haversine formula;
  - quadrupole fit with explicitly written trigonometric functions and numpy.linalg.lstsq;
  - for the 5 kpc catalogue: Galactic coordinates, angular separation and position angle from astropy
    (a coordinate transformation independent of the main analysis);
  - template and mass recipe typed in again / written anew.

Usage: python3 -I independent_reanalysis.py <all_columns_catalog.fits> <wide_binaries_5kpc_clean.fits> <mamajek.txt>
                                            <pilot_dr3.json> <supplementary.json> <replication_5kpc.json> [output.json]
"""
import sys, json, math
import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u

cat1, cat2, mam, ref_pilot, ref_suppl, ref_repl = sys.argv[1:7]
out_json = sys.argv[7] if len(sys.argv) > 7 else None
ARC = 180.0 / math.pi * 3600.0
res = {}; checks = []

def compare(name, val, ref, tol):
    ok = bool(abs(val - ref) <= tol)
    checks.append(dict(quantity=name, reanalysis=float(val), main_analysis=float(ref), difference=float(val - ref), tolerance=tol, ok=ok))
    print(f"   [{'OK ' if ok else 'FAIL'}] {name}: reanalysis {val:+.6f} | main analysis {ref:+.6f} | difference {val-ref:+.1e}")

# ---------- spherical trigonometry ----------
def haversine(lon1, lat1, lon2, lat2):          # all in radians
    return 2 * np.arcsin(np.sqrt(np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2))

def pos_angle(lon1, lat1, lon2, lat2):          # position angle from 1 to 2, from north through east
    dl = lon2 - lon1
    return np.arctan2(np.sin(dl) * np.cos(lat2), np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dl))

def midpoint_pa(l1, b1, l2, b2):
    """Position angle of the separation vector at the midpoint of the pair, and the coordinates of the midpoint."""
    pa1 = pos_angle(l1, b1, l2, b2)             # at the position of star 1, towards star 2
    pa2 = pos_angle(l2, b2, l1, b1) + np.pi     # at the position of star 2, same sense
    # mean of the two directions (averaged as angles 2*PA, because only the axis matters)
    c = np.cos(2 * pa1) + np.cos(2 * pa2); s = np.sin(2 * pa1) + np.sin(2 * pa2)
    pa = 0.5 * np.arctan2(s, c)
    dl = (l2 - l1 + np.pi) % (2 * np.pi) - np.pi
    return pa, l1 + dl / 2, (b1 + b2) / 2

def X_axis(pa, l, b, la, ba):
    """X for an axis with Galactic coordinates (la, ba): X = (sin^2 psi / 2) cos 2(PA - PA_axis)."""
    cospsi = np.sin(b) * np.sin(ba) + np.cos(b) * np.cos(ba) * np.cos(l - la)
    pa_ax = np.arctan2(np.sin(la - l) * np.cos(ba), np.cos(b) * np.sin(ba) - np.sin(b) * np.cos(ba) * np.cos(la - l))
    sin2 = 1 - cospsi ** 2
    return 0.5 * sin2 * np.cos(2 * (pa - pa_ax)), sin2

def quad_lsq(pa, l, b):
    """Least squares for (Q_xx, Q_yy, Q_xy, Q_xz, Q_yz); data cos 2PA and sin 2PA, variance 1/2 each."""
    sb, cb, sl, cl = np.sin(b), np.cos(b), np.sin(l), np.cos(l)
    D1 = np.column_stack([sb**2 * cl**2 - cb**2 - sl**2, sb**2 * sl**2 - cb**2 - cl**2, 2 * sb**2 * cl * sl + 2 * sl * cl, -2 * sb * cb * cl, -2 * sb * cb * sl])
    D2 = np.column_stack([2 * sb * cl * sl, -2 * sb * sl * cl, 2 * sb * (sl**2 - cl**2), -2 * cb * sl, 2 * cb * cl])
    Dm = np.vstack([D1, D2]); y = np.concatenate([np.cos(2 * pa), np.sin(2 * pa)])
    q, *_ = np.linalg.lstsq(Dm, y, rcond=None)
    C = 0.5 * np.linalg.inv(Dm.T @ Dm)
    bz = np.array([-1, -1, 0, 0, 0.0]); bd = np.array([1, -1, 0, 0, 0.0])
    return float(bz @ q), float(np.sqrt(bz @ C @ bz)), float(bd @ q), float(np.sqrt(bd @ C @ bd))

# ---------- mass recipe (written anew) ----------
rows = []
with open(mam) as f:
    head = None
    for line in f:
        if line.startswith("#SpT"):
            head = line.split(); continue
        if head is None:
            continue
        if line.startswith("#"):
            break
        parts = line.split()
        try:
            rows.append((float(parts[head.index("M_G")]), float(parts[head.index("Msun")])))
        except (ValueError, IndexError):
            pass
tab = np.array(sorted(rows))
mono = np.r_[True, np.diff(tab[:, 0]) > 0]; tab = tab[mono]
def star_mass(G, plx, bprp):
    MG = G - 10 + 5 * np.log10(plx)
    m = np.interp(MG, tab[:, 0], tab[:, 1])
    return np.where(np.isfinite(bprp) & (MG > 3.25 * bprp + 9.625), 0.6, m)

# ---------- template (typed in from the analysis plan) ----------
EDGES = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.2, 4.0, 5.5, 8.0]
EPS = [0.0018, 0.0037, 0.0067, 0.0092, 0.0119, 0.0142, 0.0152, 0.0148, 0.0161, 0.0163]
def template(x):
    out = np.zeros_like(x)
    for lo, hi, e in zip(EDGES[:-1], EDGES[1:], EPS):
        out[(x >= lo) & (x < hi)] = e
    return out

# =================== discovery catalogue (El-Badry et al. 2021) ===================
print("=== Catalogue 1: El-Badry, Rix & Heintz (2021) ===")
with fits.open(cat1, memmap=True) as h:
    t = h[1].data
    c = {k: np.array(t[k], float) for k in ["l1", "b1", "l2", "b2", "ra1", "dec1", "ra2", "dec2", "parallax1", "parallax2", "parallax_error1", "parallax_error2",
                                             "phot_g_mean_mag1", "phot_g_mean_mag2", "bp_rp1", "bp_rp2", "R_chance_align"]}
rad = np.radians
theta = haversine(rad(c["ra1"]), rad(c["dec1"]), rad(c["ra2"]), rad(c["dec2"])) * ARC          # arcsec
w1 = c["parallax_error1"] ** -2; w2 = c["parallax_error2"] ** -2
plx = (w1 * c["parallax1"] + w2 * c["parallax2"]) / (w1 + w2)
s_au = theta * 1000.0 / plx
pa, lm, bm = midpoint_pa(rad(c["l1"]), rad(c["b1"]), rad(c["l2"]), rad(c["b2"]))
mtot = star_mass(c["phot_g_mean_mag1"], plx, c["bp_rp1"]) + star_mass(c["phot_g_mean_mag2"], plx, c["bp_rp2"])
x = s_au / (7029.0 * np.sqrt(mtot))
R = c["R_chance_align"]
base = (R < 0.1) & (theta >= 8.0)

P = json.load(open(ref_pilot)); Z = json.load(open(ref_suppl))
# (a) main test
S1 = base & (x >= 0.1) & (x < 8.0)
print(f" main sample S1: N = {int(S1.sum())}")
compare("S1: number of pairs", int(S1.sum()), sum(r["n"] for r in P["S1_bins"]), 0)
axes = {"x (Galactic centre)": (0.0, 0.0), "y (rotation)": (math.pi / 2, 0.0), "z (north Galactic pole)": (0.0, math.pi / 2)}
res["S1_amp"] = {}
for name, (la, ba) in axes.items():
    X, sin2 = X_axis(pa[S1], lm[S1], bm[S1], la, ba)
    e = template(x[S1]); hfun = 15.0 / 8.0 * sin2 ** 2
    A = float(np.sum(e * X) / np.sum(e * e * hfun)); sig = float(np.sqrt(np.sum(e * e * sin2 ** 2 / 8)) / np.sum(e * e * hfun))
    res["S1_amp"][name] = [A, sig]
    print(f"  amplitude, axis {name}: A = {A:+.4f} ± {sig:.4f}")
    compare(f"S1: amplitude A, axis {name}", A, P["S1_amp"][name][0], 5e-4)
    compare(f"S1: error of A, axis {name}", sig, P["S1_amp"][name][1], 5e-5)
res["S1_bins"] = []
for row in P["S1_bins"]:
    lo, hi = row["bin"]
    m = S1 & (x >= lo) & (x < hi)
    vals = []
    for k, (name, (la, ba)) in enumerate(axes.items()):
        X, sin2 = X_axis(pa[m], lm[m], bm[m], la, ba)
        vals.append([float(X.mean()), float(np.sqrt(np.sum(sin2 ** 2 / 8)) / m.sum())])
    res["S1_bins"].append(dict(bin=[lo, hi], n=int(m.sum()), X=vals))
    # At the bin edges a single pair can change bin through rounding (haversine instead of chord formula);
    # hence a tolerance of 2 pairs and of 5e-5 in the mean (the measurement errors are 1e-3 to 3e-3).
    compare(f"S1: number in x {lo}-{hi}", int(m.sum()), row["n"], 2)
    for k in range(3):
        compare(f"S1: <X> axis {k} in x {lo}-{hi}", vals[k][0], row["X"][k][0], 5e-5)
# (b) alignment with the plane, discovery sample
res["Z1"] = {}
for key, (lo, hi) in {"s2-10": (2e3, 1e4), "s10-80": (1e4, 8e4), "s10-20": (1e4, 2e4), "s20-80": (2e4, 8e4)}.items():
    m = base & (s_au >= lo) & (s_au < hi)
    q = quad_lsq(pa[m], lm[m], bm[m]); res["Z1"][key] = [int(m.sum())] + list(q)
    print(f"  {key}: N = {int(m.sum())}  Q_zz = {q[0]:+.5f} ± {q[1]:.5f}   Q_xx-Q_yy = {q[2]:+.5f} ± {q[3]:.5f}")
    compare(f"discovery {key}: number", int(m.sum()), Z["Z1"][key][0], 0)
    compare(f"discovery {key}: Q_zz", q[0], Z["Z1"][key][1], 2e-5)
    compare(f"discovery {key}: error of Q_zz", q[1], Z["Z1"][key][2], 2e-6)
    compare(f"discovery {key}: Q_xx-Q_yy", q[2], Z["Z1"][key][3], 2e-5)

# =================== catalogue out to 5 kpc ===================
print("\n=== Catalogue 2: Gaia Wide Binaries (5 kpc) ===")
with fits.open(cat2, memmap=True) as h:
    t = h[1].data
    d = {k: np.array(t[k], float) for k in ["ra1", "dec1", "ra2", "dec2", "parallax1", "parallax2", "parallax_error1", "parallax_error2", "R_chance_align"]}
w1 = d["parallax_error1"] ** -2; w2 = d["parallax_error2"] ** -2
plx2 = (w1 * d["parallax1"] + w2 * d["parallax2"]) / (w1 + w2)
dist2 = 1000.0 / plx2
c1 = SkyCoord(d["ra1"] * u.deg, d["dec1"] * u.deg, frame="icrs").galactic
c2 = SkyCoord(d["ra2"] * u.deg, d["dec2"] * u.deg, frame="icrs").galactic
theta2 = c1.separation(c2).arcsec
s2 = theta2 * dist2
pa_a = c1.position_angle(c2).rad; pa_b = c2.position_angle(c1).rad + np.pi
pa2 = 0.5 * np.arctan2(np.sin(2 * pa_a) + np.sin(2 * pa_b), np.cos(2 * pa_a) + np.cos(2 * pa_b))
l1r, b1r, l2r, b2r = c1.l.rad, c1.b.rad, c2.l.rad, c2.b.rad
dl = (l2r - l1r + np.pi) % (2 * np.pi) - np.pi
lm2 = l1r + dl / 2; bm2 = (b1r + b2r) / 2
base2 = (d["R_chance_align"] < 0.1) & (theta2 >= 8.0) & np.isfinite(s2)
Rr = json.load(open(ref_repl))
res["Z2"] = {}
for key, m, ref in [("replication", base2 & (dist2 > 1000.0) & (s2 >= 1e4) & (s2 < 8e4), Rr["main"]),
                    ("inside1kpc_newcat", base2 & (dist2 <= 1000.0) & (s2 >= 1e4) & (s2 < 8e4), Rr["inside1kpc"]),
                    ("all5kpc", base2 & (s2 >= 1e4) & (s2 < 8e4), Z["Z2"]["all5kpc"])]:
    q = quad_lsq(pa2[m], lm2[m], bm2[m]); res["Z2"][key] = [int(m.sum())] + list(q)
    print(f"  {key}: N = {int(m.sum())}  Q_zz = {q[0]:+.5f} ± {q[1]:.5f}   Q_xx-Q_yy = {q[2]:+.5f} ± {q[3]:.5f}")
    compare(f"{key}: number", int(m.sum()), ref[0], 0)
    compare(f"{key}: Q_zz", q[0], ref[1], 2e-5)
    compare(f"{key}: error of Q_zz", q[1], ref[2], 2e-6)
# illustrative fraction (|b| < 30 deg): separation vector closer to the direction of the plane (PA near 90 deg) than to its normal
m = base2 & (s2 >= 1e4) & (s2 < 8e4) & (np.abs(np.degrees(bm2)) < 30)
npar = int(np.sum(np.abs(np.cos(pa2[m])) < math.cos(math.pi / 4)))
res["Z7"] = [int(m.sum()), npar, int(m.sum()) - npar]
print(f"  |b| < 30 deg, 10-80 kAU: {npar} rather parallel to the plane, {int(m.sum()) - npar} rather perpendicular")
compare("full catalogue |b|<30: number", int(m.sum()), Z["Z7"]["full catalogue 10-80 kAU"][0], 0)
compare("full catalogue |b|<30: rather parallel", npar, Z["Z7"]["full catalogue 10-80 kAU"][1], 0)

nbad = sum(1 for k in checks if not k["ok"])
print(f"\nTOTAL: {len(checks)} comparisons, of which {len(checks) - nbad} agree and {nbad} differ")
if out_json:
    json.dump(dict(results=res, comparisons=checks), open(out_json, "w"), indent=1)
sys.exit(0 if nbad == 0 else 1)
