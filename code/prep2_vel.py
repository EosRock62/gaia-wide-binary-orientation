"""
Second preparation step: relative motion vector of the pairs in the plane of the sky (Galactic Cartesian),
components parallel and perpendicular to the separation vector with errors, systemic velocity, height above the plane.
BLIND: prints no statistic on the sense of rotation or the direction of motion.
Usage: python3 -I prep2_vel.py <catalogue.fits> <wb_prepared.npz> <output.npz>
"""
import sys, numpy as np
from astropy.io import fits

cat, prep, out = sys.argv[1], sys.argv[2], sys.argv[3]
AG = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
               [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
               [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])
cols = ["ra1", "dec1", "ra2", "dec2", "pmra1", "pmdec1", "pmra2", "pmdec2", "pmra_error1", "pmdec_error1",
        "pmra_error2", "pmdec_error2", "pmra_pmdec_corr1", "pmra_pmdec_corr2", "dr2_radial_velocity1", "dr2_radial_velocity2",
        "source_id1"]
with fits.open(cat, memmap=True) as h:
    t = h[1].data
    d = {c: np.array(t[c]) for c in cols}
p = np.load(prep)
assert np.array_equal(p["id1"], d["source_id1"])
nm = p["nm"].astype(float); shat = p["shat"].astype(float)
plx = 1000.0 / p["dist"]

def basis(ra, dec):
    a = np.radians(ra); de = np.radians(dec)
    ea = np.column_stack([-np.sin(a), np.cos(a), np.zeros_like(a)])
    ed = np.column_stack([-np.sin(de) * np.cos(a), -np.sin(de) * np.sin(a), np.cos(de)])
    return ea, ed

ea1, ed1 = basis(d["ra1"], d["dec1"]); ea2, ed2 = basis(d["ra2"], d["dec2"])
mu1 = d["pmra1"][:, None] * ea1 + d["pmdec1"][:, None] * ed1          # mas/yr, ICRS Cartesian
mu2 = d["pmra2"][:, None] * ea2 + d["pmdec2"][:, None] * ed2
dmu = (mu2 - mu1) @ AG.T                                               # Galactic Cartesian
musys = 0.5 * (mu1 + mu2) @ AG.T
that = np.cross(nm, shat)                                              # in the plane of the sky, perpendicular to the separation vector
k = 4.74047 / plx
v_par = np.sum(dmu * shat, axis=1) * k                                 # km/s, along the separation vector
v_perp = np.sum(dmu * that, axis=1) * k                                # km/s, perpendicular to it  (sign = sense of rotation, L.n)
vvec = (dmu - np.sum(dmu * nm, axis=1)[:, None] * nm) * k[:, None]     # relative velocity in the plane of the sky

def var_along(u_gal, ea, ed, sa, sd, rho):
    u = u_gal @ AG                                                     # to ICRS
    ua = np.sum(u * ea, axis=1); ud = np.sum(u * ed, axis=1)
    return ua * ua * sa * sa + ud * ud * sd * sd + 2 * ua * ud * rho * sa * sd

e_perp = np.sqrt(var_along(that, ea1, ed1, d["pmra_error1"], d["pmdec_error1"], d["pmra_pmdec_corr1"])
                 + var_along(that, ea2, ed2, d["pmra_error2"], d["pmdec_error2"], d["pmra_pmdec_corr2"])) * k
e_par = np.sqrt(var_along(shat, ea1, ed1, d["pmra_error1"], d["pmdec_error1"], d["pmra_pmdec_corr1"])
                + var_along(shat, ea2, ed2, d["pmra_error2"], d["pmdec_error2"], d["pmra_pmdec_corr2"])) * k

# systemic velocity (tangential) relative to the local standard of rest, height above the plane
vsys = (musys - np.sum(musys * nm, axis=1)[:, None] * nm) * k[:, None]
vsun = np.array([11.1, 12.24, 7.25])
vsun_t = vsun[None, :] - (nm @ vsun)[:, None] * nm
vlsr_t = vsys + vsun_t
zheight = p["dist"] * nm[:, 2] + 20.0
rv = np.where(np.isfinite(d["dr2_radial_velocity1"]), d["dr2_radial_velocity1"], d["dr2_radial_velocity2"])
np.savez_compressed(out, v_par=v_par, v_perp=v_perp, e_par=e_par, e_perp=e_perp, vvec=vvec.astype(np.float32),
                    vlsr_t=vlsr_t.astype(np.float32), zheight=zheight, rv=rv)
print("pairs:", v_par.size)
print("fraction with |v_perp|/error >= 2 (all):", float(np.mean(np.abs(v_perp) / e_perp >= 2)))
x, R, th = p["x"], p["R"], p["theta_arcsec"]
S1 = (R < 0.1) & (th >= 8.0) & (x >= 0.1) & (x < 8.0)
for lo, hi in [(0.1, 0.6), (0.6, 1.5), (1.5, 2.5), (2.5, 8.0)]:
    m = S1 & (x >= lo) & (x < hi)
    sn = np.abs(v_perp[m]) / e_perp[m]
    print(f"  x {lo}-{hi}: N={int(m.sum())}, fraction S/N>=2: {np.mean(sn>=2):.2f}, S/N>=3: {np.mean(sn>=3):.2f}; median error of v_perp = {np.median(e_perp[m]):.3f} km/s; with radial velocity: {np.mean(np.isfinite(rv[m])):.2f}")
print("check of the modulus: median |vvec| / vp(first preparation) =", float(np.nanmedian(np.linalg.norm(vvec, axis=1)[S1] / p['vp'][S1])))
