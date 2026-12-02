"""
Null test with unrelated pairs of stars ("optical pairs") from the Gaia DR3 star table: grid kernels.

An optical pair consists of two stars of the star table that are close together on the sky but are not physically
associated: their parallaxes or their proper motions differ significantly (plan of 23 Nov 2026 for the optical-pair
test, Section 2).  The brighter star is the primary.  For every pair the terms of the normal equations of the
five-parameter quadrupole fit (wbpa.quad_fit) are added to a cell of an accumulator, so that the fit can be evaluated
afterwards for any combination of cells without storing the pairs.

Cell index: (sky region of the primary, angular separation, magnitude of the fainter star, |b| of the primary,
magnitude of the primary).  Per cell 21 numbers are stored: number of pairs, right-hand side (5), upper triangle of
the matrix (15).
"""
import numpy as np
from numba import njit, prange

ARC = 206264.80624709636          # arcsec per radian
D2R = np.pi / 180.0
KV = 4.74047                      # km/s per (mas/yr)/mas
NQ = 21

TH_EDGES = np.array([2.0, 4.0, 8.0, 11.0, 15.0, 21.0, 30.0, 42.0, 60.0, 85.0, 120.0, 170.0, 240.0])  # arcsec
G2_EDGES = np.array([-99.0, 15.0, 16.0, 17.0, 18.0, 99.0])                                           # fainter star
B_EDGES = np.array([0.0, 15.0, 30.0, 60.0, 90.0001])                                                 # |b| of the primary, degrees
G1_EDGES = np.array([-99.0, 12.0, 14.0, 16.0, 99.0])                                                 # primary
N_SEC = 24                                                                                           # longitude sectors per hemisphere
N_REG = 2 * N_SEC
SHAPE = (N_REG, TH_EDGES.size - 1, G2_EDGES.size - 1, B_EDGES.size - 1, G1_EDGES.size - 1)
N_CELL = int(np.prod(SHAPE))


@njit(cache=True)
def _bin(x, edges):
    """Index k with edges[k] <= x < edges[k+1], clipped to the valid range."""
    n = edges.size - 1
    k = 0
    while k < n - 1 and x >= edges[k + 1]:
        k += 1
    return k


@njit(cache=True)
def add_pair(row, n1x, n1y, n1z, n2x, n2y, n2z):
    """Add one pair (unit vectors of the two stars, Galactic Cartesian) to an accumulator row of length 21.
    The geometry is that of wbpa.geometry and wbpa.quad_fit."""
    mx = n1x + n2x; my = n1y + n2y; mz = n1z + n2z
    r = np.sqrt(mx * mx + my * my + mz * mz)
    mx /= r; my /= r; mz /= r
    dx = n2x - n1x; dy = n2y - n1y; dz = n2z - n1z
    dr = dx * mx + dy * my + dz * mz
    dx -= dr * mx; dy -= dr * my; dz -= dr * mz
    th = np.sqrt(dx * dx + dy * dy + dz * dz)
    h = np.sqrt(mx * mx + my * my)
    if th == 0.0 or h == 0.0:
        return
    sx = dx / th; sy = dy / th; sz = dz / th
    ex = -my / h; ey = mx / h; ez = 0.0                                     # e_e = z x n / |z x n|
    nx = my * ez - mz * ey; ny = mz * ex - mx * ez; nz = mx * ey - my * ex  # e_n = n x e_e
    cn = sx * nx + sy * ny + sz * nz; ce = sx * ex + sy * ey + sz * ez
    Qs = cn * cn - ce * ce; Us = 2.0 * cn * ce
    m1 = (nx * nx - nz * nz - (ex * ex - ez * ez), ny * ny - nz * nz - (ey * ey - ez * ez),
          2.0 * (nx * ny - ex * ey), 2.0 * (nx * nz - ex * ez), 2.0 * (ny * nz - ey * ez))
    m2 = (2.0 * (nx * ex - nz * ez), 2.0 * (ny * ey - nz * ez),
          2.0 * (nx * ey + ny * ex), 2.0 * (nx * ez + nz * ex), 2.0 * (ny * ez + nz * ey))
    row[0] += 1.0
    k = 6
    for a in range(5):
        row[1 + a] += m1[a] * Qs + m2[a] * Us
        for c in range(a, 5):
            row[k] += m1[a] * m1[c] + m2[a] * m2[c]
            k += 1


@njit(cache=True)
def add_pairs(l1, b1, l2, b2, cell, acc):
    """Accumulate a given list of pairs (angles in degrees); used to verify add_pair against wbpa.quad_fit."""
    for i in range(l1.size):
        a1 = l1[i] * D2R; d1 = b1[i] * D2R; a2 = l2[i] * D2R; d2 = b2[i] * D2R
        add_pair(acc[cell[i]], np.cos(d1) * np.cos(a1), np.cos(d1) * np.sin(a1), np.sin(d1),
                 np.cos(d2) * np.cos(a2), np.cos(d2) * np.sin(a2), np.sin(d2))


@njit(cache=True)
def core(cen, m0, m1, l, b, start, nlg, off, hb, P, E, G, MUL, MUB, EM, thmin, thmax, nsig, depth, dv0, orient, acc, oi, oj, oth):
    """Optical pairs around the centres cen[m0:m1] (row indices of the cell-sorted star table).

    A star j forms an optical pair with the centre i if
      - j is fainter than i (equal magnitudes: larger row index), so that every unordered pair of the table is
        counted once, with the brighter star as primary;
      - thmin <= theta < thmax  (arcsec);
      - the two stars are unrelated:
          |p_i - p_j| >= nsig * sqrt(e_i^2 + e_j^2) + depth * max(p_i, p_j)^2 / 1000      (distances differ by more
              than `depth` pc at nsig sigma; parallaxes in mas),  or
          |mu_i - mu_j| >= dv0 * max(p_i, p_j) / 4.74047 + nsig * sqrt(em_i^2 + em_j^2)   (tangential velocities differ
              by more than dv0 km/s at nsig sigma; proper motions in mas/yr).
    orient = False: the pairs are only counted.  If the output arrays oi, oj, oth have non-zero size the pairs are
    listed as well (validation).  Returns the number of pairs."""
    npair = 0; cap = oi.size
    nbands = nlg.size
    n_th = TH_EDGES.size - 1; n_g2 = G2_EDGES.size - 1; n_b = B_EDGES.size - 1; n_g1 = G1_EDGES.size - 1
    th_out = thmax / ARC; th_in = thmin / ARC
    thdeg = th_out / D2R
    st = np.sin(th_out)
    h_out = np.sin(0.5 * th_out) ** 2; h_in = np.sin(0.5 * th_in) ** 2
    kmu = dv0 / KV
    for m in range(m0, m1):
        i = cen[m]
        p1 = np.float64(P[i]); e1 = np.float64(E[i]); G1 = np.float64(G[i]); em1 = np.float64(EM[i])
        bi = b[i]
        l1 = l[i] * D2R; b1 = bi * D2R
        k0 = int(np.floor((bi - thdeg + 90.0) / hb)); k1 = int(np.floor((bi + thdeg + 90.0) / hb))
        if k0 < 0: k0 = 0
        if k1 > nbands - 1: k1 = nbands - 1
        cb1 = np.cos(b1); sb1 = np.sin(b1); cl1 = np.cos(l1); sl1 = np.sin(l1)
        full = st >= cb1
        dl = np.pi
        if not full:
            dl = np.arcsin(st / cb1)
        sec = int(l[i] / 360.0 * N_SEC)
        if sec > N_SEC - 1: sec = N_SEC - 1
        reg = sec
        if bi >= 0.0: reg += N_SEC
        base_cell = _bin(abs(bi), B_EDGES) * n_g1 + _bin(G1, G1_EDGES)
        n1x = cb1 * cl1; n1y = cb1 * sl1; n1z = sb1
        mul1 = np.float64(MUL[i]); mub1 = np.float64(MUB[i])
        m1x = -mul1 * sl1 - mub1 * sb1 * cl1; m1y = mul1 * cl1 - mub1 * sb1 * sl1; m1z = mub1 * cb1
        for k in range(k0, k1 + 1):
            nl = nlg[k]; w = 2.0 * np.pi / nl
            c0 = 0; c1 = nl - 1
            if (not full) and dl < np.pi - w:
                c0 = int(np.floor((l1 - dl) / w)); c1 = int(np.floor((l1 + dl) / w))
                if c1 - c0 + 1 >= nl:
                    c0 = 0; c1 = nl - 1
            for c in range(c0, c1 + 1):
                cc = c % nl
                if cc < 0: cc += nl
                base = off[k] + cc
                for j in range(start[base], start[base + 1]):
                    G2 = np.float64(G[j])
                    if G2 < G1 or (G2 == G1 and j <= i):
                        continue
                    db = b[j] - bi
                    if db > thdeg or db < -thdeg:
                        continue
                    b2 = b[j] * D2R; l2 = l[j] * D2R
                    cb2 = np.cos(b2)
                    sdb = np.sin(0.5 * (b2 - b1)); sdl = np.sin(0.5 * (l2 - l1))
                    hh = sdb * sdb + cb1 * cb2 * sdl * sdl
                    if hh < h_in or hh >= h_out:
                        continue
                    p2 = np.float64(P[j]); e2 = np.float64(E[j])
                    pm = p1 if p1 > p2 else p2
                    sb2 = np.sin(b2); cl2 = np.cos(l2); sl2 = np.sin(l2)
                    n2x = cb2 * cl2; n2y = cb2 * sl2; n2z = sb2
                    if abs(p1 - p2) < nsig * np.sqrt(e1 * e1 + e2 * e2) + depth * pm * pm / 1000.0:
                        # parallaxes compatible: test the proper motions (tangent vectors, projected onto the plane
                        # perpendicular to the mean direction, as in ind_lib._dmu_perp)
                        mul2 = np.float64(MUL[j]); mub2 = np.float64(MUB[j]); em2 = np.float64(EM[j])
                        m2x = -mul2 * sl2 - mub2 * sb2 * cl2; m2y = mul2 * cl2 - mub2 * sb2 * sl2; m2z = mub2 * cb2
                        ux = n1x + n2x; uy = n1y + n2y; uz = n1z + n2z
                        un = np.sqrt(ux * ux + uy * uy + uz * uz)
                        ux /= un; uy /= un; uz /= un
                        dx = m2x - m1x; dy = m2y - m1y; dz = m2z - m1z
                        dr = dx * ux + dy * uy + dz * uz
                        dx -= dr * ux; dy -= dr * uy; dz -= dr * uz
                        if np.sqrt(dx * dx + dy * dy + dz * dz) < kmu * pm + nsig * np.sqrt(em1 * em1 + em2 * em2):
                            continue
                    th = 2.0 * np.arcsin(np.sqrt(hh)) * ARC
                    cell = ((reg * n_th + _bin(th, TH_EDGES)) * n_g2 + _bin(G2, G2_EDGES)) * (n_b * n_g1) + base_cell
                    if orient:
                        add_pair(acc[cell], n1x, n1y, n1z, n2x, n2y, n2z)
                    else:
                        acc[cell, 0] += 1.0
                    if npair < cap:
                        oi[npair] = i; oj[npair] = j; oth[npair] = th
                    npair += 1
    return npair


@njit(cache=True, parallel=True)
def accumulate(cen, bounds, l, b, start, nlg, off, hb, P, E, G, MUL, MUB, EM, thmin, thmax, nsig, depth, dv0, orient, acc3, counts):
    """Run `core` on the blocks cen[bounds[c]:bounds[c+1]]; block c accumulates into acc3[c].  Every block is summed
    separately, so that the result does not depend on the number of threads."""
    ei = np.empty(0, np.int64); ef = np.empty(0, np.float64)
    for c in prange(bounds.size - 1):
        counts[c] = core(cen, bounds[c], bounds[c + 1], l, b, start, nlg, off, hb, P, E, G, MUL, MUB, EM, thmin, thmax, nsig, depth,
                         dv0, orient, acc3[c], ei, ei, ef)


def unpack(row):
    """Accumulator row(s) of shape (..., 21) -> N (...), rhs (..., 5), F (..., 5, 5)."""
    row = np.asarray(row)
    N = row[..., 0]; rhs = row[..., 1:6]
    F = np.zeros(row.shape[:-1] + (5, 5))
    k = 6
    for a in range(5):
        for c in range(a, 5):
            F[..., a, c] = row[..., k]; F[..., c, a] = row[..., k]
            k += 1
    return N, rhs, F
