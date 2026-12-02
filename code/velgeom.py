"""Geometry of the relative motion: from (ra, dec, pmra, pmdec) of both stars, the components of the relative motion
parallel/perpendicular to the separation vector in the plane of the sky. Differences are taken in 3-D (no artefact from the rotation of the local basis)."""
import numpy as np
AG = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
               [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
               [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])   # ICRS -> Galactic

def basis(ra, dec):
    a = np.radians(ra); de = np.radians(dec)
    n = np.column_stack([np.cos(de) * np.cos(a), np.cos(de) * np.sin(a), np.sin(de)])
    ea = np.column_stack([-np.sin(a), np.cos(a), np.zeros_like(a)])
    ed = np.column_stack([-np.sin(de) * np.cos(a), -np.sin(de) * np.sin(a), np.cos(de)])
    return n, ea, ed

def pair_geometry(ra1, dec1, ra2, dec2):
    n1, _, _ = basis(ra1, dec1); n2, _, _ = basis(ra2, dec2)
    n1 = n1 @ AG.T; n2 = n2 @ AG.T
    nm = n1 + n2; nm /= np.linalg.norm(nm, axis=1)[:, None]
    dv = n2 - n1
    sp = dv - np.sum(dv * nm, axis=1)[:, None] * nm
    th = np.linalg.norm(sp, axis=1)
    return nm, sp / th[:, None], th

def rel_motion(ra1, dec1, ra2, dec2, pmra1, pmdec1, pmra2, pmdec2, nm, shat):
    """Returns dmu (Galactic, mas/yr, 3-D), its components parallel and perpendicular to the separation vector, and the systemic motion."""
    _, ea1, ed1 = basis(ra1, dec1); _, ea2, ed2 = basis(ra2, dec2)
    mu1 = pmra1[:, None] * ea1 + pmdec1[:, None] * ed1
    mu2 = pmra2[:, None] * ea2 + pmdec2[:, None] * ed2
    dmu = (mu2 - mu1) @ AG.T
    musys = 0.5 * (mu1 + mu2) @ AG.T
    that = np.cross(nm, shat)
    return dmu, np.sum(dmu * shat, axis=1), np.sum(dmu * that, axis=1), musys, that, (ea1, ed1, ea2, ed2)

def var_along(u_gal, ea, ed, sa, sd, rho):
    u = u_gal @ AG
    ua = np.sum(u * ea, axis=1); ud = np.sum(u * ed, axis=1)
    return ua * ua * sa * sa + ud * ud * sd * sd + 2 * ua * ud * rho * sa * sd
