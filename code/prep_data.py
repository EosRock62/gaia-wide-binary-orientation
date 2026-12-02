"""
Preparation of the wide-binary catalogue (El-Badry, Rix & Heintz 2021, Gaia EDR3; Zenodo 4435257).
For every pair: line of sight, projected separation direction (Galactic Cartesian), masses, r_M, scaled separation
x = s/r_M, position-angle quantities X_k and velocity quantities.
BLIND: this script prints no orientation statistic, only sample sizes.
Usage: python3 -I prep_data.py <catalogue.fits> <mamajek.txt> <output.npz> [--shift]
"""
import sys, numpy as np
from astropy.io import fits

cat, mam, out = sys.argv[1], sys.argv[2], sys.argv[3]

# ---- main-sequence mass-luminosity relation (Pecaut & Mamajek, version 2022.04.16) ----
MG, MS = [], []
with open(mam) as f:
    lines = f.readlines()
i0 = [i for i, l in enumerate(lines) if l.startswith("#SpT")][0]
hdr = lines[i0].split()
iMG, iM = hdr.index("M_G"), hdr.index("Msun")
for l in lines[i0 + 1:]:
    if l.startswith("#"):
        break
    p = l.split()
    try:
        mg = float(p[iMG]); ms = float(p[iM])
    except (ValueError, IndexError):
        continue
    MG.append(mg); MS.append(ms)
MG = np.array(MG); MS = np.array(MS)
o = np.argsort(MG); MG = MG[o]; MS = MS[o]
# monotonic envelope (the table is essentially monotonic)
keep = np.concatenate([[True], np.diff(MG) > 0]); MG = MG[keep]; MS = MS[keep]
print(f"mass table: {MG.size} nodes, M_G {MG.min():.2f}..{MG.max():.2f}, mass {MS.max():.2f}..{MS.min():.3f}")

def ms_mass(mg):
    return np.interp(mg, MG, MS)

cols = ["source_id1", "source_id2", "parallax1", "parallax2", "parallax_error1", "parallax_error2",
        "parallax_over_error1", "parallax_over_error2", "pmra1", "pmra2", "pmdec1", "pmdec2",
        "pmra_error1", "pmra_error2", "pmdec_error1", "pmdec_error2", "phot_g_mean_mag1", "phot_g_mean_mag2",
        "bp_rp1", "bp_rp2", "ruwe1", "ruwe2", "l1", "b1", "l2", "b2", "ra1", "dec1", "ra2", "dec2",
        "pairdistance", "sep_AU", "R_chance_align", "Sigma18", "dr2_radial_velocity1", "dr2_radial_velocity2",
        "ecl_lat1", "ecl_lon1"]
with fits.open(cat, memmap=True) as h:
    t = h[1].data
    d = {c: np.array(t[c]) for c in cols}
    btype = np.array(t["binary_type"]).astype(str)
N = d["l1"].size
print("pairs in the catalogue:", N)

def lb2vec(l, b):
    l = np.radians(l); b = np.radians(b)
    return np.column_stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])

AG = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
               [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
               [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])   # ICRS -> Galactic

def radec2galvec(ra, dec):
    ra = np.radians(ra); dec = np.radians(dec)
    v = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    return v @ AG.T

def ang_deg(ra1, de1, ra2, de2):
    r1, d1, r2, d2 = map(np.radians, (ra1, de1, ra2, de2))
    return np.degrees(2 * np.arcsin(np.sqrt(np.sin(0.5 * (d2 - d1)) ** 2 + np.cos(d1) * np.cos(d2) * np.sin(0.5 * (r2 - r1)) ** 2)))

SHIFT = len(sys.argv) > 4 and sys.argv[4] == "--shift"
if not SHIFT:
    n1 = lb2vec(d["l1"], d["b1"]); n2 = lb2vec(d["l2"], d["b2"])
    chk = radec2galvec(d["ra1"][:20000], d["dec1"][:20000])
    print("check of the rotation matrix ICRS->Galactic: max. deviation [arcsec] =",
          float(np.max(np.linalg.norm(chk - n1[:20000], axis=1)) * 206264.8))
else:
    # shifted catalogue (chance pairs): one star was displaced by 0.5 deg/cos(dec) in RA during the search.
    c1 = np.cos(np.radians(d["dec1"])); c2 = np.cos(np.radians(d["dec2"]))
    opts = [(d["ra1"] + 0.5 / c1, d["ra2"]), (d["ra1"] - 0.5 / c1, d["ra2"]), (d["ra1"], d["ra2"] + 0.5 / c2), (d["ra1"], d["ra2"] - 0.5 / c2)]
    dev = np.array([np.abs(ang_deg(a, d["dec1"], b_, d["dec2"]) / d["pairdistance"] - 1.0) for a, b_ in opts])
    best = np.argmin(dev, axis=0)
    ra1s = np.choose(best, [o[0] for o in opts]); ra2s = np.choose(best, [o[1] for o in opts])
    good_shift = dev[best, np.arange(best.size)] < 0.01
    print("shifted catalogue: fraction of reconstructed pairs:", float(good_shift.mean()), " options:", np.bincount(best, minlength=4))
    n1 = radec2galvec(ra1s, d["dec1"]); n2 = radec2galvec(ra2s, d["dec2"])
nm = n1 + n2; nm /= np.linalg.norm(nm, axis=1)[:, None]
dv = n2 - n1
sp = dv - np.sum(dv * nm, axis=1)[:, None] * nm
theta = np.linalg.norm(sp, axis=1)                    # angular separation [rad] (small angle)
shat = sp / theta[:, None]
X = shat ** 2 - (1.0 - nm ** 2) / 2.0                 # X_k for k = x (GC), y (rotation), z (NGP)

# ---- distance, masses ----
w1 = 1 / d["parallax_error1"] ** 2; w2 = 1 / d["parallax_error2"] ** 2
plx = (d["parallax1"] * w1 + d["parallax2"] * w2) / (w1 + w2)       # weighted mean [mas]
dist = 1000.0 / plx
MG1 = d["phot_g_mean_mag1"] + 5 * np.log10(plx) - 10
MG2 = d["phot_g_mean_mag2"] + 5 * np.log10(plx) - 10
def comp_mass(MGc, bprp):
    wd = np.isfinite(bprp) & (MGc > 3.25 * bprp + 9.625)
    m = ms_mass(MGc)
    m[wd] = 0.6
    return m, wd
m1, wd1 = comp_mass(MG1, d["bp_rp1"]); m2, wd2 = comp_mass(MG2, d["bp_rp2"])
mtot = m1 + m2
s_au = theta * 206264.806 * dist                      # projected separation [AU] with the mean parallax
rM = 7029.0 * np.sqrt(mtot)                           # MOND radius [AU], a0 = 1.2e-10 m/s^2
x = s_au / rM

# ---- relative velocity in the plane of the sky ----
dmu_ra = d["pmra2"] - d["pmra1"]; dmu_de = d["pmdec2"] - d["pmdec1"]
dmu = np.hypot(dmu_ra, dmu_de)
e_dmu = np.sqrt((dmu_ra ** 2 * (d["pmra_error1"] ** 2 + d["pmra_error2"] ** 2)
                 + dmu_de ** 2 * (d["pmdec_error1"] ** 2 + d["pmdec_error2"] ** 2))) / np.maximum(dmu, 1e-9)
vp = 4.74047 * dmu / plx                               # km/s
e_vp = 4.74047 * e_dmu / plx
vc = 29.7847 * np.sqrt(mtot / s_au)                    # Newtonian circular velocity at s [km/s]
vt = vp / vc
e_vt = e_vp / vc

np.savez_compressed(out, id1=d["source_id1"], id2=d["source_id2"], nm=nm.astype(np.float32), shat=shat.astype(np.float32),
                    X=X, dist=dist, plx_snr=np.minimum(d["parallax_over_error1"], d["parallax_over_error2"]),
                    m1=m1, m2=m2, wd1=wd1, wd2=wd2, mtot=mtot, s_au=s_au, sep_cat=d["sep_AU"], x=x,
                    R=d["R_chance_align"], Sigma18=d["Sigma18"], ruwe1=d["ruwe1"], ruwe2=d["ruwe2"],
                    vt=vt, e_vt=e_vt, vp=vp, e_vp=e_vp, G1=d["phot_g_mean_mag1"], G2=d["phot_g_mean_mag2"],
                    l=d["l1"], b=d["b1"], ecl_lat=d["ecl_lat1"], ecl_lon=d["ecl_lon1"], ra=d["ra1"], dec=d["dec1"],
                    theta_arcsec=theta * 206264.806, btype=btype,
                    good_shift=(good_shift if SHIFT else np.ones(N, bool)))

# ---- sample sizes only (no orientation statistic!) ----
bins = [(0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 8.0)]
R = d["R_chance_align"]
print("s_au versus catalogue sep_AU (median ratio):", np.nanmedian(s_au / d["sep_AU"]))
print("types:", {k: int((btype == k).sum()) for k in np.unique(btype)})
for label, sel in [("R<0.1", R < 0.1), ("R<0.1, d<500pc", (R < 0.1) & (dist < 500)), ("R<0.1, d<300pc", (R < 0.1) & (dist < 300)),
                   ("R<0.01", R < 0.01), ("all (incl. R>=0.1 / NaN)", np.ones(N, bool))]:
    print(f"{label:28s} total {int(sel.sum()):8d} | " + "  ".join(f"{lo}-{hi}: {int((sel & (x >= lo) & (x < hi)).sum())}" for lo, hi in bins))
print("median total mass (R<0.1):", np.median(mtot[R < 0.1]), " median r_M [kAU]:", np.median(rM[R < 0.1]) / 1000)
