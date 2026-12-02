"""
Independent selection of wide binaries from the Gaia DR3 source table: grid search kernels.

Pair criteria (plan of 23 Nov 2026, Section 3): projected separation and minimum angle, parallax
consistency, proper-motion consistency with a bound orbit.  None of them depends on the position angle.
All angles in the star tables are Galactic longitude/latitude in degrees; proper motions are the Galactic
components (mu_l cos b, mu_b) in mas/yr.
"""
import numpy as np
from numba import njit

ARC = 206264.80624709636          # arcsec per radian = AU per parsec
D2R = np.pi / 180.0
KV = 4.74047                      # km/s per (mas/yr)/mas
VC0 = 29.7847                     # circular velocity [km/s] for 1 Msun at 1 AU
SIG_MAX = 0.8                     # km/s, upper limit of the velocity-difference uncertainty
F_BOUND = 1.5                     # dv <= F_BOUND v_c + 2 sig_dv
NB_RADIUS_AU = 5.0 * ARC          # 5 pc in AU (environment filter)
NB_DV = 5.0                       # km/s
NB_MAX = 30

AG = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
               [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
               [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])   # ICRS -> Galactic


def read_mass_table(path):
    """Main-sequence M_G - mass relation (Pecaut & Mamajek table, version 2022.04.16), ascending in M_G."""
    MG, MS = [], []
    with open(path) as f:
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
    keep = np.concatenate([[True], np.diff(MG) > 0])
    return MG[keep], MS[keep]


def icrs_to_gal(ra, dec, pmra, pmdec):
    """Positions and proper motions from ICRS to Galactic coordinates (degrees, mas/yr)."""
    a = np.radians(ra); d = np.radians(dec)
    ca, sa, cd, sd = np.cos(a), np.sin(a), np.cos(d), np.sin(d)
    n = np.stack([cd * ca, cd * sa, sd], axis=1)
    ea = np.stack([-sa, ca, np.zeros_like(a)], axis=1)
    ed = np.stack([-sd * ca, -sd * sa, cd], axis=1)
    mu = pmra[:, None] * ea + pmdec[:, None] * ed
    ng = n @ AG.T; mug = mu @ AG.T
    l = np.arctan2(ng[:, 1], ng[:, 0]) % (2 * np.pi)
    b = np.arcsin(np.clip(ng[:, 2], -1, 1))
    el = np.stack([-np.sin(l), np.cos(l), np.zeros_like(l)], axis=1)
    eb = np.stack([-np.sin(b) * np.cos(l), -np.sin(b) * np.sin(l), np.cos(b)], axis=1)
    return np.degrees(l), np.degrees(b), np.sum(mug * el, axis=1), np.sum(mug * eb, axis=1)


def make_grid(l_deg, b_deg, cell_arcsec=150.0):
    """Sort stars into latitude bands of equal height, each divided into longitude cells.
    Returns order (row permutation), start (first row of each cell), nl (cells per band), off (first cell of each band), hb."""
    nb = int(np.ceil(180.0 * 3600.0 / cell_arcsec))
    hb = 180.0 / nb
    ib = np.minimum(((b_deg + 90.0) / hb).astype(np.int32), nb - 1)
    blo = -90.0 + hb * np.arange(nb); bhi = blo + hb
    absmin = np.where((blo < 0) & (bhi > 0), 0.0, np.minimum(np.abs(blo), np.abs(bhi)))
    nl = np.maximum(1, np.floor(360.0 * np.cos(np.radians(absmin)) / hb)).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(nl)]).astype(np.int64)
    cid = np.minimum((l_deg / 360.0 * nl[ib]).astype(np.int32), (nl[ib] - 1).astype(np.int32))
    cid += off[ib].astype(np.int32)
    del ib
    order = np.argsort(cid, kind="stable")
    start = np.searchsorted(cid[order], np.arange(off[-1] + 1)).astype(np.int64)
    return order, start, nl, off, hb


@njit(cache=True)
def _interp(x, xs, ys):
    n = xs.size
    if x <= xs[0]:
        return ys[0]
    if x >= xs[n - 1]:
        return ys[n - 1]
    lo = 0; hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    t = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + t * (ys[hi] - ys[lo])


@njit(cache=True)
def comp_mass(MGc, bprp, MGt, MSt):
    if np.isfinite(bprp) and MGc > 3.25 * bprp + 9.625:
        return 0.6
    return _interp(MGc, MGt, MSt)


@njit(cache=True)
def _dmu_perp(l1, b1, mul1, mub1, l2, b2, mul2, mub2):
    """|difference of the two proper-motion vectors|, projected onto the plane perpendicular to the mean direction (radians in, mas/yr out)."""
    cl1 = np.cos(l1); sl1 = np.sin(l1); cb1 = np.cos(b1); sb1 = np.sin(b1)
    cl2 = np.cos(l2); sl2 = np.sin(l2); cb2 = np.cos(b2); sb2 = np.sin(b2)
    m1x = -mul1 * sl1 - mub1 * sb1 * cl1; m1y = mul1 * cl1 - mub1 * sb1 * sl1; m1z = mub1 * cb1
    m2x = -mul2 * sl2 - mub2 * sb2 * cl2; m2y = mul2 * cl2 - mub2 * sb2 * sl2; m2z = mub2 * cb2
    nx = cb1 * cl1 + cb2 * cl2; ny = cb1 * sl1 + cb2 * sl2; nz = sb1 + sb2
    nn = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= nn; ny /= nn; nz /= nn
    dx = m2x - m1x; dy = m2y - m1y; dz = m2z - m1z
    dr = dx * nx + dy * ny + dz * nz
    dx -= dr * nx; dy -= dr * ny; dz -= dr * nz
    return np.sqrt(dx * dx + dy * dy + dz * dz)


@njit(cache=True)
def eval_pair(l1, b1, p1, e1, mul1, mub1, em1, G1, br1, l2, b2, p2, e2, mul2, mub2, em2, G2, br2, MGt, MSt, smin, smax, thmin):
    """Evaluate criteria 1-3 for one pair (angles in radians). Returns (ok, theta["], s[AU], dv, sig_dv, M_tot)."""
    w1 = 1.0 / (e1 * e1); w2 = 1.0 / (e2 * e2)
    pbar = (p1 * w1 + p2 * w2) / (w1 + w2)
    dp = abs(p1 - p2); sp = 3.0 * np.sqrt(e1 * e1 + e2 * e2)
    if dp > sp + pbar * pbar * (2.0 * smax / ARC) / 1000.0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    sdb = np.sin(0.5 * (b2 - b1)); sdl = np.sin(0.5 * (l2 - l1))
    h = sdb * sdb + np.cos(b1) * np.cos(b2) * sdl * sdl
    th = 2.0 * np.arcsin(np.sqrt(h)) * ARC
    if th < thmin:
        return False, th, 0.0, 0.0, 0.0, 0.0
    s = th * 1000.0 / pbar
    if s < smin or s >= smax:
        return False, th, s, 0.0, 0.0, 0.0
    if dp > sp + pbar * pbar * (2.0 * s / ARC) / 1000.0:
        return False, th, s, 0.0, 0.0, 0.0
    sg = KV * np.sqrt(em1 * em1 + em2 * em2) / pbar
    if sg > SIG_MAX:
        return False, th, s, 0.0, sg, 0.0
    lg = 5.0 * np.log10(pbar) - 10.0
    mt = comp_mass(G1 + lg, br1, MGt, MSt) + comp_mass(G2 + lg, br2, MGt, MSt)
    vc = VC0 * np.sqrt(mt / s)
    dv = KV * _dmu_perp(l1, b1, mul1, mub1, l2, b2, mul2, mub2) / pbar
    if dv > F_BOUND * vc + 2.0 * sg:
        return False, th, s, dv, sg, mt
    return True, th, s, dv, sg, mt


@njit(cache=True)
def search(lA, bA, idxA, lB, bB, idxB, startB, nlB, offB, hb, P, E, MUL, MUB, EM, G, BR, mode, MGt, MSt, smin, smax, thmin,
           oi, oj, oth, os_, odv, osg, omt):
    """Grid search.  Centres: rows of table A; partners: rows of table B (cell-sorted, cell index startB/nlB/offB).
    idxA/idxB map table rows to rows of the attribute arrays (P, E, ...).
    mode 0: same star table, partner has the smaller parallax (ties: larger row index)  -> every unordered pair once
    mode 1: cross search, partner parallax <= centre parallax;  mode 2: cross search, partner parallax < centre parallax.
    Returns the number of pairs found (output arrays are filled up to their capacity)."""
    n = 0; cap = oi.size
    nbands = nlB.size
    for i in range(lA.size):
        a = idxA[i]
        p1 = np.float64(P[a]); e1 = np.float64(E[a])
        l1 = lA[i] * D2R; b1 = bA[i] * D2R
        thmax = smax * p1 / 1000.0 / ARC                      # rad
        thdeg = thmax / D2R
        k0 = int(np.floor((bA[i] - thdeg + 90.0) / hb)); k1 = int(np.floor((bA[i] + thdeg + 90.0) / hb))
        if k0 < 0: k0 = 0
        if k1 > nbands - 1: k1 = nbands - 1
        cb1 = np.cos(b1); st = np.sin(thmax)
        full = (thmax >= 0.5 * np.pi) or (st >= cb1)
        dl = np.pi
        if not full:
            dl = np.arcsin(st / cb1)
        mul1 = np.float64(MUL[a]); mub1 = np.float64(MUB[a]); em1 = np.float64(EM[a]); G1 = np.float64(G[a]); br1 = np.float64(BR[a])
        for k in range(k0, k1 + 1):
            nl = nlB[k]; w = 2.0 * np.pi / nl
            c0 = 0; c1 = nl - 1
            if (not full) and dl < np.pi - w:
                c0 = int(np.floor((l1 - dl) / w)); c1 = int(np.floor((l1 + dl) / w))
                if c1 - c0 + 1 >= nl:
                    c0 = 0; c1 = nl - 1
            for c in range(c0, c1 + 1):
                cc = c % nl
                if cc < 0: cc += nl
                base = offB[k] + cc
                for j in range(startB[base], startB[base + 1]):
                    q = idxB[j]
                    p2 = np.float64(P[q])
                    if mode == 0:
                        if p2 > p1 or (p2 == p1 and q <= a): continue
                    elif mode == 1:
                        if p2 > p1 or q == a: continue
                    else:
                        if p2 >= p1 or q == a: continue
                    ok, th, s, dv, sg, mt = eval_pair(l1, b1, p1, e1, mul1, mub1, em1, G1, br1,
                                                      lB[j] * D2R, bB[j] * D2R, p2, np.float64(E[q]), np.float64(MUL[q]), np.float64(MUB[q]),
                                                      np.float64(EM[q]), np.float64(G[q]), np.float64(BR[q]), MGt, MSt, smin, smax, thmin)
                    if ok:
                        if n < cap:
                            oi[n] = i; oj[n] = j; oth[n] = th; os_[n] = s; odv[n] = dv; osg[n] = sg; omt[n] = mt
                        n += 1
    return n


@njit(cache=True)
def brute(l1, b1, T1, id1, l2, b2, T2, id2, same, MGt, MSt, smin, smax, thmin, oi, oj):
    """Direct search over all combinations of two small tables (validation of the grid search).
    T1, T2: attribute arrays of shape (n, 7) in the order P, E, MUL, MUB, EM, G, BR; id1, id2: star identifiers.
    same = True: both tables are the same star table (each unordered pair once)."""
    n = 0
    for i in range(l1.size):
        j0 = i + 1 if same else 0
        for j in range(j0, l2.size):
            if id1[i] == id2[j]:
                continue
            ok, th, s, dv, sg, mt = eval_pair(l1[i] * D2R, b1[i] * D2R, T1[i, 0], T1[i, 1], T1[i, 2], T1[i, 3], T1[i, 4], T1[i, 5], T1[i, 6],
                                              l2[j] * D2R, b2[j] * D2R, T2[j, 0], T2[j, 1], T2[j, 2], T2[j, 3], T2[j, 4], T2[j, 5], T2[j, 6],
                                              MGt, MSt, smin, smax, thmin)
            if ok:
                if n < oi.size:
                    oi[n] = i; oj[n] = j
                n += 1
    return n


@njit(cache=True)
def count_neighbours(cen, l, b, start, nlg, off, hb, P, E, MUL, MUB, out):
    """Environment filter: for each centre star (row index of the cell-sorted table), count stars within a projected
    radius of 5 pc with consistent parallax (3 sigma) and tangential velocity difference below 5 km/s.
    Counting stops at NB_MAX + 1."""
    nbands = nlg.size
    for m in range(cen.size):
        i = cen[m]
        p1 = np.float64(P[i]); e1 = np.float64(E[i])
        l1 = l[i] * D2R; b1 = b[i] * D2R
        thmax = NB_RADIUS_AU * p1 / 1000.0 / ARC
        thdeg = thmax / D2R
        k0 = int(np.floor((b[i] - thdeg + 90.0) / hb)); k1 = int(np.floor((b[i] + thdeg + 90.0) / hb))
        if k0 < 0: k0 = 0
        if k1 > nbands - 1: k1 = nbands - 1
        cb1 = np.cos(b1); st = np.sin(min(thmax, 0.5 * np.pi))
        full = (thmax >= 0.5 * np.pi) or (st >= cb1)
        dl = np.pi
        if not full:
            dl = np.arcsin(st / cb1)
        mul1 = np.float64(MUL[i]); mub1 = np.float64(MUB[i])
        sth2 = np.sin(0.5 * min(thmax, np.pi)) ** 2
        cnt = 0
        for k in range(k0, k1 + 1):
            if cnt > NB_MAX: break
            nl = nlg[k]; w = 2.0 * np.pi / nl
            c0 = 0; c1 = nl - 1
            if (not full) and dl < np.pi - w:
                c0 = int(np.floor((l1 - dl) / w)); c1 = int(np.floor((l1 + dl) / w))
                if c1 - c0 + 1 >= nl:
                    c0 = 0; c1 = nl - 1
            for c in range(c0, c1 + 1):
                if cnt > NB_MAX: break
                cc = c % nl
                if cc < 0: cc += nl
                base = off[k] + cc
                for j in range(start[base], start[base + 1]):
                    if j == i: continue
                    p2 = np.float64(P[j]); e2 = np.float64(E[j])
                    if abs(p1 - p2) > 3.0 * np.sqrt(e1 * e1 + e2 * e2): continue
                    b2 = b[j] * D2R; l2 = l[j] * D2R
                    sdb = np.sin(0.5 * (b2 - b1)); sdl = np.sin(0.5 * (l2 - l1))
                    if sdb * sdb + cb1 * np.cos(b2) * sdl * sdl > sth2: continue
                    dv = KV * _dmu_perp(l1, b1, mul1, mub1, l2, b2, np.float64(MUL[j]), np.float64(MUB[j])) / p1
                    if dv < NB_DV:
                        cnt += 1
                        if cnt > NB_MAX: break
        out[m] = cnt
