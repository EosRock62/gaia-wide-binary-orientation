"""
Independent selection of wide binaries from Gaia DR3 (plan of 23 Nov 2026).  Driver with sub-commands:

  build   <chunk_dir> <mass_table> <work_dir>   star table, cell-sorted, plus shifted copy
  search  <work_dir>                            real pair search and cross search against the shifted copy
  brute   <work_dir>                            validation of the grid search against a direct search on sky patches
  filter  <work_dir>                            environment and multiplicity filters, class table, retained classes
  inject  <work_dir> [n_inj] [seed]             injection test with synthetic isotropic companions
  (the orientation measurement itself is in ind_analyse.py)

No sub-command of this file prints an orientation statistic of real pairs.
"""
import sys, os, json, glob, hashlib, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ind_lib as L

SMIN, SMAX, THMIN = 2000.0, 80000.0, 8.0
S_EDGES = np.array([2000.0, 5000.0, 10000.0, 20000.0, 40000.0, 80000.0])
SIG_EDGES = np.array([0.0, 0.05, 0.1, 0.2, 0.4, 0.8])
B_EDGES = np.array([0.0, 15.0, 30.0, 90.0001])
F_MAX, N_MIN = 0.20, 100
ATTR = ["P", "E", "MUL", "MUB", "EM", "G", "BR"]


def shift_positions(l, b, p):
    """Shifted copy (plan, Section 4): arc = max(0.5 deg, 4 * 80" * parallax[mas])."""
    arc = np.maximum(0.5, 4.0 * 80.0 * p / 3600.0)
    ls = l.copy(); bs = b.copy()
    low = np.abs(b) <= 80.0
    ls[low] = (l[low] + arc[low] / np.cos(np.radians(b[low]))) % 360.0
    bs[~low] = b[~low] - np.sign(b[~low]) * arc[~low]
    return ls, bs


def save_grid(wd, tag, l, b):
    order, start, nl, off, hb = L.make_grid(l, b)
    np.save(f"{wd}/start{tag}.npy", start); np.save(f"{wd}/nl{tag}.npy", nl); np.save(f"{wd}/off{tag}.npy", off)
    return order, hb


def load_tables(wd, shifted=True):
    t = {k: np.load(f"{wd}/{k}.npy", mmap_mode="r") for k in ATTR + ["l", "b"]}
    t["start"] = np.load(f"{wd}/start.npy"); t["nl"] = np.load(f"{wd}/nl.npy"); t["off"] = np.load(f"{wd}/off.npy")
    meta = json.load(open(f"{wd}/meta.json")); t["hb"] = meta["hb"]; t["n"] = meta["n"]
    t["MGt"] = np.load(f"{wd}/MGt.npy"); t["MSt"] = np.load(f"{wd}/MSt.npy")
    if shifted:
        for k in ["ls", "bs", "idxs"]:
            t[k] = np.load(f"{wd}/{k}.npy", mmap_mode="r")
        t["starts"] = np.load(f"{wd}/starts.npy"); t["nls"] = np.load(f"{wd}/nls.npy"); t["offs"] = np.load(f"{wd}/offs.npy")
    return t


def run_search(t, lA, bA, idxA, lB, bB, idxB, startB, nlB, offB, mode, cap=4_000_000):
    while True:
        oi = np.empty(cap, np.int64); oj = np.empty(cap, np.int64)
        o = [np.empty(cap, np.float32) for _ in range(5)]
        n = L.search(lA, bA, idxA, lB, bB, idxB, startB, nlB, offB, t["hb"], t["P"], t["E"], t["MUL"], t["MUB"], t["EM"], t["G"], t["BR"],
                     mode, t["MGt"], t["MSt"], SMIN, SMAX, THMIN, oi, oj, *o)
        if n <= cap:
            return oi[:n].copy(), oj[:n].copy(), [x[:n].copy() for x in o]
        cap = int(n * 1.05) + 10


def cmd_build(chunk_dir, mass_table, wd):
    """Star table in cell-sorted order (one .npy file per column) and the shifted copy.  Columns are processed one at
    a time to keep the memory footprint small."""
    tmp = wd + "/tmp"; os.makedirs(tmp, exist_ok=True)
    files = sorted(glob.glob(os.path.join(chunk_dir, "chunk_*.npz")))
    ll, bb = [], []
    ntot = 0
    for k, f in enumerate(files):
        d = np.load(f)
        ok = (d["ruwe"] < 1.4) & np.isfinite(d["pmra"]) & np.isfinite(d["pmdec"])
        ntot += ok.size
        l, b, mul, mub = L.icrs_to_gal(d["ra"][ok], d["dec"][ok], d["pmra"][ok].astype(float), d["pmdec"][ok].astype(float))
        ll.append(l); bb.append(b)
        np.savez(f"{tmp}/c{k:03d}.npz", sid=d["source_id"][ok], P=d["parallax"][ok], E=d["parallax_error"][ok],
                 MUL=mul.astype(np.float32), MUB=mub.astype(np.float32),
                 EM=np.sqrt(0.5 * (d["pmra_error"][ok].astype(float) ** 2 + d["pmdec_error"][ok].astype(float) ** 2)).astype(np.float32),
                 G=d["phot_g_mean_mag"][ok], BR=d["bp_rp"][ok])
    l = np.concatenate(ll); del ll
    b = np.concatenate(bb); del bb
    n = l.size
    print(f"chunks: {len(files)}; stars downloaded: {ntot}; after RUWE < 1.4 and finite proper motions: {n}", flush=True)
    order, hb = save_grid(wd, "", l, b)
    l = l[order]; np.save(f"{wd}/l.npy", l)
    b = b[order]; np.save(f"{wd}/b.npy", b)
    P = None
    for col in ["sid"] + ATTR:
        a = np.concatenate([np.load(f"{tmp}/c{k:03d}.npz")[col] for k in range(len(files))])[order]
        np.save(f"{wd}/{col}.npy", a)
        if col == "P":
            P = a.astype(np.float64)
        del a
    del order
    ls, bs = shift_positions(l, b, P)
    del l, b, P
    orders, _ = save_grid(wd, "s", ls, bs)
    np.save(f"{wd}/ls.npy", ls[orders]); np.save(f"{wd}/bs.npy", bs[orders]); np.save(f"{wd}/idxs.npy", orders.astype(np.int64))
    MGt, MSt = L.read_mass_table(mass_table)
    np.save(f"{wd}/MGt.npy", MGt); np.save(f"{wd}/MSt.npy", MSt)
    json.dump(dict(n=int(n), hb=hb, n_chunks=len(files), n_downloaded=int(ntot)), open(f"{wd}/meta.json", "w"))
    for f in glob.glob(f"{tmp}/c*.npz"):
        os.remove(f)
    os.rmdir(tmp)
    print("star table written:", wd)


def cmd_search(wd):
    t = load_tables(wd)
    n = t["n"]; ident = np.arange(n, dtype=np.int64)
    t0 = time.time()
    i, j, o = run_search(t, t["l"], t["b"], ident, t["l"], t["b"], ident, t["start"], t["nl"], t["off"], 0)
    print(f"real search: {i.size} candidate pairs (criteria 1-3)   [{time.time()-t0:.0f} s]")
    np.savez(f"{wd}/pairs_raw.npz", i=i, j=j, th=o[0], s=o[1], dv=o[2], sg=o[3], mt=o[4])
    t0 = time.time()
    # pass 1: centre = original star, partner = shifted star with parallax <= centre
    i1, j1, o1 = run_search(t, t["l"], t["b"], ident, t["ls"], t["bs"], t["idxs"], t["starts"], t["nls"], t["offs"], 1)
    # pass 2: centre = shifted star, partner = original star with parallax < centre
    i2, j2, o2 = run_search(t, t["ls"], t["bs"], t["idxs"], t["l"], t["b"], ident, t["start"], t["nl"], t["off"], 2)
    io = np.concatenate([i1, j2])                         # row of the original star (real table)
    js = np.concatenate([j1, i2])                         # row of the shifted star in the shifted table
    oc = [np.concatenate([a, b_]) for a, b_ in zip(o1, o2)]
    print(f"cross search: {io.size} cross pairs (pass 1: {i1.size}, pass 2: {i2.size})   [{time.time()-t0:.0f} s]")
    np.savez(f"{wd}/cross_raw.npz", io=io, js=js, jo=np.asarray(t["idxs"])[js], th=oc[0], s=oc[1], dv=oc[2], sg=oc[3], mt=oc[4])


PATCHES = [("seam l=0, b=+20", lambda l, b, p: ((l < 1.2) | (l > 358.8)) & (b > 19.0) & (b < 21.5)),
           ("north polar cap", lambda l, b, p: b > 88.3),
           ("south polar cap", lambda l, b, p: b < -88.3),
           ("mid latitude", lambda l, b, p: (l > 120) & (l < 122.5) & (b > -45) & (b < -43)),
           ("low latitude", lambda l, b, p: (l > 200) & (l < 200.8) & (b > 2.0) & (b < 2.8)),
           ("nearby stars, all sky (parallax > 20 mas)", lambda l, b, p: p > 20.0)]


def cmd_brute(wd):
    """Compare the grid search with a direct search: real pairs and cross pairs, on sky patches."""
    t = load_tables(wd)
    l = np.asarray(t["l"]); b = np.asarray(t["b"]); P = np.asarray(t["P"])
    ls = np.asarray(t["ls"]); bs = np.asarray(t["bs"]); idxs = np.asarray(t["idxs"])
    pr = np.load(f"{wd}/pairs_raw.npz"); cr = np.load(f"{wd}/cross_raw.npz")
    cap = 4_000_000; oi = np.empty(cap, np.int64); oj = np.empty(cap, np.int64)
    allok = True
    for name, fn in PATCHES:
        m = fn(l, b, P); rows = np.flatnonzero(m)
        T = np.ascontiguousarray(np.stack([np.asarray(t[k])[rows].astype(float) for k in ATTR], axis=1))
        nb = L.brute(l[rows], b[rows], T, rows, l[rows], b[rows], T, rows, True, t["MGt"], t["MSt"], SMIN, SMAX, THMIN, oi, oj)
        direct = {(min(a, c), max(a, c)) for a, c in zip(rows[oi[:nb]].tolist(), rows[oj[:nb]].tolist())}
        sel = m[pr["i"]] & m[pr["j"]]
        grid = {(min(a, c), max(a, c)) for a, c in zip(pr["i"][sel].tolist(), pr["j"][sel].tolist())}
        same = direct == grid
        # cross pairs: original stars in the patch against shifted stars whose shifted position lies in the patch
        ms = fn(ls, bs, P[idxs]); srows = np.flatnonzero(ms)
        Ts = np.ascontiguousarray(np.stack([np.asarray(t[k])[idxs[srows]].astype(float) for k in ATTR], axis=1))
        nc = L.brute(l[rows], b[rows], T, rows, ls[srows], bs[srows], Ts, idxs[srows], False, t["MGt"], t["MSt"], SMIN, SMAX, THMIN, oi, oj)
        directc = set(zip(rows[oi[:nc]].tolist(), srows[oj[:nc]].tolist()))
        selc = m[cr["io"]] & ms[cr["js"]]
        gridc = set(zip(cr["io"][selc].tolist(), cr["js"][selc].tolist()))
        samec = directc == gridc
        allok &= same and samec
        print(f"{name:42s} stars {rows.size:7d}  real pairs: direct {len(direct):6d}, grid {len(grid):6d}, identical: {same}"
              f"   cross pairs: direct {len(directc):6d}, grid {len(gridc):6d}, identical: {samec}")
    print("BRUTE-FORCE VALIDATION:", "PASSED" if allok else "FAILED")
    return allok


def neighbour_counts(t, rows):
    u, inv = np.unique(rows, return_inverse=True)
    out = np.zeros(u.size, np.int32)
    L.count_neighbours(u.astype(np.int64), t["l"], t["b"], t["start"], t["nl"], t["off"], t["hb"], t["P"], t["E"], t["MUL"], t["MUB"], out)
    return out[inv]


def class_index(s, sg, babs):
    a = np.clip(np.searchsorted(S_EDGES, s, side="right") - 1, 0, S_EDGES.size - 2)
    c = np.clip(np.searchsorted(SIG_EDGES, sg, side="right") - 1, 0, SIG_EDGES.size - 2)
    e = np.clip(np.searchsorted(B_EDGES, babs, side="right") - 1, 0, B_EDGES.size - 2)
    return (a * (SIG_EDGES.size - 1) + c) * (B_EDGES.size - 1) + e


def apply_filters(t, pr, cr, n):
    """Criteria 4 and 5 for real pairs (pr) and cross pairs (cr). Returns boolean masks and neighbour counts."""
    G = np.asarray(t["G"])
    prim = np.where(G[pr["i"]] <= G[pr["j"]], pr["i"], pr["j"])
    nb_r = neighbour_counts(t, prim); k4 = nb_r <= L.NB_MAX
    cnt = np.bincount(pr["i"][k4], minlength=n) + np.bincount(pr["j"][k4], minlength=n)
    keep_r = k4 & (cnt[pr["i"]] == 1) & (cnt[pr["j"]] == 1)
    nb_c = neighbour_counts(t, cr["io"]); c4 = nb_c <= L.NB_MAX
    co = np.bincount(cr["io"][c4], minlength=n); cs = np.bincount(cr["jo"][c4], minlength=n)
    keep_c = c4 & (cnt[cr["io"]] == 0) & (co[cr["io"]] == 1) & (cnt[cr["jo"]] == 0) & (cs[cr["jo"]] == 1)
    return keep_r, keep_c, prim, nb_r, nb_c


def cmd_filter(wd):
    t = load_tables(wd)
    n = t["n"]
    pr = dict(np.load(f"{wd}/pairs_raw.npz")); cr = dict(np.load(f"{wd}/cross_raw.npz"))
    t0 = time.time()
    keep_r, keep_c, prim, nb_r, nb_c = apply_filters(t, pr, cr, n)
    b = np.asarray(t["b"])
    cl_r = class_index(pr["s"], pr["sg"], np.abs(b[prim])); cl_c = class_index(cr["s"], cr["sg"], np.abs(b[cr["io"]]))
    ncl = (S_EDGES.size - 1) * (SIG_EDGES.size - 1) * (B_EDGES.size - 1)
    Nc = np.bincount(cl_r[keep_r], minlength=ncl); Nx = np.bincount(cl_c[keep_c], minlength=ncl)
    f = np.where(Nc > 0, 0.5 * Nx / np.maximum(Nc, 1), np.inf)
    ret = (Nc >= N_MIN) & (f <= F_MAX)
    print(f"real candidates {pr['i'].size}; after environment filter {int((nb_r <= L.NB_MAX).sum())}; after multiplicity filter {int(keep_r.sum())}")
    print(f"cross pairs {cr['io'].size}; after environment filter {int((nb_c <= L.NB_MAX).sum())}; after multiplicity filter {int(keep_c.sum())}   [{time.time()-t0:.0f} s]")
    print("\nclass table (N_cand, N_cross/2, chance fraction f; * = retained)")
    rows = []
    for a in range(S_EDGES.size - 1):
        for e in range(B_EDGES.size - 1):
            line = f" s {S_EDGES[a]/1000:4.0f}-{S_EDGES[a+1]/1000:3.0f} kAU  |b| {B_EDGES[e]:2.0f}-{min(B_EDGES[e+1],90):2.0f}: "
            for c in range(SIG_EDGES.size - 1):
                k = (a * (SIG_EDGES.size - 1) + c) * (B_EDGES.size - 1) + e
                line += f" {Nc[k]:7d} {0.5*Nx[k]:8.1f} {min(f[k], 9.99):5.2f}{'*' if ret[k] else ' '} |"
                rows.append(dict(s=[float(S_EDGES[a]), float(S_EDGES[a + 1])], sig=[float(SIG_EDGES[c]), float(SIG_EDGES[c + 1])],
                                 babs=[float(B_EDGES[e]), float(min(B_EDGES[e + 1], 90))], n_cand=int(Nc[k]), n_cross_half=float(0.5 * Nx[k]),
                                 retained=bool(ret[k])))
            print(line)
    print("  (columns: sig_dv 0-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.4 | 0.4-0.8 km/s)")
    json.dump(rows, open(f"{wd}/classes.json", "w"), indent=1)
    h = hashlib.sha256(open(f"{wd}/classes.json", "rb").read()).hexdigest()
    open(f"{wd}/classes.sha256", "w").write(h + "  classes.json\n" + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print("class file checksum:", h)
    sel_r = keep_r & ret[cl_r]; sel_c = keep_c & ret[cl_c]
    print("\nretained sample by separation bin: N pairs, expected chance pairs, chance fraction")
    summ = []
    for a in range(S_EDGES.size - 1):
        m = sel_r & (pr["s"] >= S_EDGES[a]) & (pr["s"] < S_EDGES[a + 1]); mc = sel_c & (cr["s"] >= S_EDGES[a]) & (cr["s"] < S_EDGES[a + 1])
        summ.append(dict(s=[float(S_EDGES[a]), float(S_EDGES[a + 1])], n=int(m.sum()), n_chance=0.5 * float(mc.sum())))
        print(f"  {S_EDGES[a]/1000:4.0f}-{S_EDGES[a+1]/1000:3.0f} kAU: {int(m.sum()):7d}  {0.5*mc.sum():8.1f}  {0.5*mc.sum()/max(m.sum(),1):.3f}")
    json.dump(summ, open(f"{wd}/sample_summary.json", "w"), indent=1)
    sid = np.load(f"{wd}/sid.npy", mmap_mode="r"); l = np.asarray(t["l"])
    sec = np.where(prim == pr["i"], pr["j"], pr["i"])
    P = np.asarray(t["P"]); E = np.asarray(t["E"]); G = np.asarray(t["G"])
    np.savez(f"{wd}/ind_pairs.npz", id1=np.asarray(sid)[prim], id2=np.asarray(sid)[sec], l1=l[prim], b1=b[prim], l2=l[sec], b2=b[sec],
             p1=P[prim], p2=P[sec], e1=E[prim], e2=E[sec], G1=G[prim], G2=G[sec], th=pr["th"], s=pr["s"], dv=pr["dv"], sg=pr["sg"], mt=pr["mt"],
             nb=nb_r, cls=cl_r, kept=keep_r, sel=sel_r)
    ls = np.asarray(t["ls"]); bs = np.asarray(t["bs"])
    np.savez(f"{wd}/ind_cross.npz", l1=l[cr["io"]], b1=b[cr["io"]], l2=ls[cr["js"]], b2=bs[cr["js"]], th=cr["th"], s=cr["s"], dv=cr["dv"], sg=cr["sg"],
             mt=cr["mt"], nb=nb_c, cls=cl_c, kept=keep_c, sel=sel_c)
    print("written: ind_pairs.npz, ind_cross.npz, classes.json, sample_summary.json")


def offset_position(l, b, pa, th):
    """Move from (l, b) [deg] by the angle th [rad] in position angle pa [rad, from Galactic north through east]."""
    lr = np.radians(l); br = np.radians(b)
    n = np.stack([np.cos(br) * np.cos(lr), np.cos(br) * np.sin(lr), np.sin(br)], axis=1)
    el = np.stack([-np.sin(lr), np.cos(lr), np.zeros_like(lr)], axis=1)
    eb = np.stack([-np.sin(br) * np.cos(lr), -np.sin(br) * np.sin(lr), np.cos(br)], axis=1)
    u = np.cos(pa)[:, None] * eb + np.sin(pa)[:, None] * el
    m = np.cos(th)[:, None] * n + np.sin(th)[:, None] * u
    return np.degrees(np.arctan2(m[:, 1], m[:, 0])) % 360.0, np.degrees(np.arcsin(np.clip(m[:, 2], -1, 1))), n, el, eb, m


def cmd_inject(wd, n_inj=400000, seed=20261123):
    """Synthetic companions with uniformly distributed position angles are added to the star table; the complete
    pipeline is run on the augmented table (work directory <wd>/inj)."""
    from wbpa import geometry, quad_fit
    rng = np.random.default_rng(seed)
    t = load_tables(wd, shifted=False)
    n = t["n"]
    l = np.asarray(t["l"]); b = np.asarray(t["b"])
    A = {k: np.asarray(t[k]) for k in ATTR}
    prim = rng.choice(n, n_inj, replace=False); tmpl = rng.integers(0, n, n_inj)
    p1 = A["P"][prim].astype(float)
    s = np.exp(rng.uniform(np.log(SMIN), np.log(SMAX), n_inj)); pa = rng.uniform(0, 2 * np.pi, n_inj)
    th = s * p1 / 1000.0 / L.ARC
    l2, b2, n1, el1, eb1, n2 = offset_position(l[prim], b[prim], pa, th)
    mu = A["MUL"][prim].astype(float)[:, None] * el1 + A["MUB"][prim].astype(float)[:, None] * eb1          # 3-D proper motion of the primary
    vorb = 0.7 * L.VC0 * np.sqrt(1.0 / s)                                                                      # km/s
    ang = rng.uniform(0, 2 * np.pi, n_inj)
    dmu = (vorb * p1 / L.KV)[:, None] * (np.cos(ang)[:, None] * eb1 + np.sin(ang)[:, None] * el1)
    mu2 = mu + dmu
    mu2 -= np.sum(mu2 * n2, axis=1)[:, None] * n2                                                              # tangent at the companion
    l2r = np.radians(l2); b2r = np.radians(b2)
    el2 = np.stack([-np.sin(l2r), np.cos(l2r), np.zeros_like(l2r)], axis=1)
    eb2 = np.stack([-np.sin(b2r) * np.cos(l2r), -np.sin(b2r) * np.sin(l2r), np.cos(b2r)], axis=1)
    em2 = A["EM"][tmpl].astype(float); e2 = A["E"][tmpl].astype(float)
    mul2 = np.sum(mu2 * el2, axis=1) + rng.normal(0, em2); mub2 = np.sum(mu2 * eb2, axis=1) + rng.normal(0, em2)
    P2 = p1 + rng.normal(0, e2)
    wi = wd + "/inj"; os.makedirs(wi, exist_ok=True)
    la = np.concatenate([l, l2]); ba = np.concatenate([b, b2])
    order, hb = save_grid(wi, "", la, ba)
    inv = np.empty(order.size, np.int64); inv[order] = np.arange(order.size)
    np.save(f"{wi}/l.npy", la[order]); np.save(f"{wi}/b.npy", ba[order])
    add = dict(P=P2, E=e2, MUL=mul2, MUB=mub2, EM=em2, G=A["G"][tmpl], BR=A["BR"][tmpl])
    for k in ATTR:
        np.save(f"{wi}/{k}.npy", np.concatenate([A[k], add[k].astype(np.float32)])[order])
    np.save(f"{wi}/MGt.npy", t["MGt"]); np.save(f"{wi}/MSt.npy", t["MSt"])
    json.dump(dict(n=int(order.size), hb=hb), open(f"{wi}/meta.json", "w"))
    del A, la, ba
    ti = load_tables(wi, shifted=False)
    N = ti["n"]; ident = np.arange(N, dtype=np.int64)
    i, j, o = run_search(ti, ti["l"], ti["b"], ident, ti["l"], ti["b"], ident, ti["start"], ti["nl"], ti["off"], 0)
    print(f"augmented table: {N} stars ({n_inj} synthetic companions); candidate pairs found: {i.size}")
    # direct evaluation of the injected pairs
    r1 = inv[prim]; r2 = inv[n + np.arange(n_inj)]
    li = np.asarray(ti["l"]); bi = np.asarray(ti["b"]); T = {k: np.asarray(ti[k]).astype(float) for k in ATTR}
    okd = np.zeros(n_inj, bool)
    for k in range(n_inj):
        a, c = r1[k], r2[k]
        okd[k] = L.eval_pair(np.radians(li[a]), np.radians(bi[a]), T["P"][a], T["E"][a], T["MUL"][a], T["MUB"][a], T["EM"][a], T["G"][a], T["BR"][a],
                             np.radians(li[c]), np.radians(bi[c]), T["P"][c], T["E"][c], T["MUL"][c], T["MUB"][c], T["EM"][c], T["G"][c], T["BR"][c],
                             ti["MGt"], ti["MSt"], SMIN, SMAX, THMIN)[0]
    key = np.minimum(i, j) * N + np.maximum(i, j)
    kinj = np.minimum(r1, r2) * N + np.maximum(r1, r2)
    found = np.isin(kinj, key)
    print(f"injected pairs satisfying criteria 1-3 by direct evaluation: {int(okd.sum())}; of these returned by the search: {int((okd & found).sum())}"
          f"; returned although not satisfying: {int((~okd & found).sum())}")
    complete = bool(np.all(found[okd])) and not np.any(found & ~okd)
    # filters and classes as for the real sample (classes fixed by the real run)
    pr = dict(i=i, j=j, th=o[0], s=o[1], dv=o[2], sg=o[3], mt=o[4])
    G = T["G"]
    primr = np.where(G[i] <= G[j], i, j)
    nb = neighbour_counts(ti, primr); k4 = nb <= L.NB_MAX
    cnt = np.bincount(i[k4], minlength=N) + np.bincount(j[k4], minlength=N)
    keep = k4 & (cnt[i] == 1) & (cnt[j] == 1)
    cl = class_index(pr["s"], pr["sg"], np.abs(bi[primr]))
    ret = np.array([r["retained"] for r in json.load(open(f"{wd}/classes.json"))])
    isinj = np.isin(key, kinj)
    res = {"n_injected": int(n_inj), "n_direct_ok": int(okd.sum()), "n_found": int((okd & found).sum()), "complete": complete}
    print("\norientation statistics of the recovered synthetic pairs (expectation: zero)")
    for name, m in [("criteria 1-3", isinj), ("+ environment and multiplicity filters", isinj & keep), ("+ retained classes", isinj & keep & ret[cl]),
                    ("+ retained classes, 10-80 kAU", isinj & keep & ret[cl] & (pr["s"] >= 10000)), ("+ retained classes, 2-10 kAU", isinj & keep & ret[cl] & (pr["s"] < 10000))]:
        nm, sh, _ = geometry(li[i[m]], bi[i[m]], li[j[m]], bi[j[m]])
        q = quad_fit(nm, sh); qq, C = q["q"], q["cov"]
        a1 = np.array([1, -1, 0, 0, 0.0]); a2 = np.array([-1, -1, 0, 0, 0.0])
        dxy, sxy, qzz, szz = a1 @ qq, np.sqrt(a1 @ C @ a1), a2 @ qq, np.sqrt(a2 @ C @ a2)
        print(f"  {name:40s} N = {int(m.sum()):7d}   Q_zz = {qzz:+.4f} +/- {szz:.4f} ({qzz/szz:+.1f} sigma)   Q_xx-Q_yy = {dxy:+.4f} +/- {sxy:.4f} ({dxy/sxy:+.1f} sigma)")
        res[name] = dict(n=int(m.sum()), qzz=[float(qzz), float(szz)], dxy=[float(dxy), float(sxy)])
    main = res["+ retained classes, 10-80 kAU"]
    passed = complete and abs(main["qzz"][0]) < 2 * main["qzz"][1] and abs(main["dxy"][0]) < 2 * main["dxy"][1]
    res["passed"] = bool(passed)
    json.dump(res, open(f"{wd}/injection_result.json", "w"), indent=1)
    print("INJECTION TEST:", "PASSED" if passed else "FAILED")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build": cmd_build(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "search": cmd_search(sys.argv[2])
    elif cmd == "brute": cmd_brute(sys.argv[2])
    elif cmd == "filter": cmd_filter(sys.argv[2])
    elif cmd == "inject": cmd_inject(sys.argv[2], *(int(x) for x in sys.argv[3:]))
    else: raise SystemExit("unknown sub-command")
