"""
Null test of the plane alignment with unrelated pairs of stars (plan of 23 Nov 2026, optical pairs).  Driver with
sub-commands:

  check      <table_dir> <ind_pairs.npz> <out_dir>             grid search against a direct search over the complete
                                                               star table; accumulated normal equations against quad_fit
  synthetic  <table_dir> <out_dir> [n_stars] [n_inj] [seed]    synthetic sky with uniformly distributed stars, without
                                                               and with injected aligned pairs
  run        <table_dir> <ind_pairs.npz> <out_dir>             accumulation for all optical pairs (T2) and for the
                                                               primaries of the binary samples as centres (T1)

<table_dir> is the star table written by `ind_run.py build`; <ind_pairs.npz> is the pair file written by
`ind_run.py filter`.  No sub-command prints an orientation statistic of real optical pairs; the measurement is
in opt_analyse.py.
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opt_lib as O
import ind_lib as L
from wbpa import geometry, quad_fit

THMIN, THMAX = 2.0, 240.0          # arcsec
NSIG, DEPTH, DV0 = 4.0, 5.0, 10.0  # sigma, pc, km/s
COLS = ["P", "E", "G", "MUL", "MUB", "EM"]
A_Z = np.array([-1.0, -1.0, 0.0, 0.0, 0.0])


def load_table(T):
    t = {k: np.load(f"{T}/{k}.npy", mmap_mode="r") for k in COLS + ["l", "b"]}
    t["start"] = np.load(f"{T}/start.npy"); t["nl"] = np.load(f"{T}/nl.npy"); t["off"] = np.load(f"{T}/off.npy")
    meta = json.load(open(f"{T}/meta.json")); t["hb"] = meta["hb"]; t["n"] = meta["n"]
    return t


def accumulate(t, cen, nblock, orient=True):
    """Sum of the accumulators of all optical pairs around the centres `cen`; returns (acc [N_CELL, 21], n_pairs)."""
    bounds = np.linspace(0, cen.size, nblock + 1).astype(np.int64)
    acc3 = np.zeros((nblock, O.N_CELL, O.NQ)); counts = np.zeros(nblock, np.int64)
    O.accumulate(cen, bounds, t["l"], t["b"], t["start"], t["nl"], t["off"], t["hb"], t["P"], t["E"], t["G"], t["MUL"], t["MUB"], t["EM"],
                 THMIN, THMAX, NSIG, DEPTH, DV0, orient, acc3, counts)
    return acc3.sum(axis=0), int(counts.sum())


def fit(row):
    """Unweighted five-parameter fit from one accumulator row."""
    N, rhs, F = O.unpack(row)
    q = np.linalg.solve(F, rhs); cov = 0.5 * np.linalg.inv(F)
    return q, cov


# ---------------------------------------------------------------- direct evaluation (numpy, independent of the kernel)
def unit(l, b):
    lr = np.radians(np.asarray(l, float)); br = np.radians(np.asarray(b, float))
    return np.stack([np.cos(br) * np.cos(lr), np.cos(br) * np.sin(lr), np.sin(br)], axis=-1)


def haversine(l1, b1, l2, b2):
    l1, b1, l2, b2 = [np.radians(np.asarray(x, float)) for x in (l1, b1, l2, b2)]
    return np.sin(0.5 * (b2 - b1)) ** 2 + np.cos(b1) * np.cos(b2) * np.sin(0.5 * (l2 - l1)) ** 2


def dmu_perp(l1, b1, mul1, mub1, l2, b2, mul2, mub2):
    def tang(l, b, mul, mub):
        lr = np.radians(np.asarray(l, float)); br = np.radians(np.asarray(b, float))
        el = np.stack([-np.sin(lr), np.cos(lr), np.zeros_like(lr)], axis=-1)
        eb = np.stack([-np.sin(br) * np.cos(lr), -np.sin(br) * np.sin(lr), np.cos(br)], axis=-1)
        return np.asarray(mul, float)[..., None] * el + np.asarray(mub, float)[..., None] * eb
    u = unit(l1, b1) + unit(l2, b2); u /= np.linalg.norm(u, axis=-1)[..., None]
    d = tang(l2, b2, mul2, mub2) - tang(l1, b1, mul1, mub1)
    d -= np.sum(d * u, axis=-1)[..., None] * u
    return np.linalg.norm(d, axis=-1)


def unrelated(l1, b1, a1, l2, b2, a2):
    """Condition 2 of the plan; a1, a2: dicts with the attributes P, E, MUL, MUB, EM (float64 arrays)."""
    pm = np.maximum(a1["P"], a2["P"])
    par = np.abs(a1["P"] - a2["P"]) >= NSIG * np.sqrt(a1["E"] ** 2 + a2["E"] ** 2) + DEPTH * pm ** 2 / 1000.0
    mot = dmu_perp(l1, b1, a1["MUL"], a1["MUB"], l2, b2, a2["MUL"], a2["MUB"]) >= DV0 / O.KV * pm + NSIG * np.sqrt(a1["EM"] ** 2 + a2["EM"] ** 2)
    return par | mot


def direct_partners(t, rows):
    """Optical partners of the primaries `rows` by direct evaluation over the complete star table."""
    n = t["n"]
    l = t["l"]; b = t["b"]
    n1 = unit(l[rows], b[rows])
    cos_pre = np.cos(1.05 * THMAX / O.ARC)
    cand = [[] for _ in rows]
    step = 4_000_000
    for a in range(0, n, step):
        e = min(n, a + step)
        n2 = unit(l[a:e], b[a:e])
        for m in range(len(rows)):
            k = np.nonzero(n2 @ n1[m] > cos_pre)[0]
            if k.size:
                cand[m].append(k + a)
    h_in = np.sin(0.5 * THMIN / O.ARC) ** 2; h_out = np.sin(0.5 * THMAX / O.ARC) ** 2
    out = []
    for m, i in enumerate(rows):
        j = np.sort(np.concatenate(cand[m])) if cand[m] else np.empty(0, np.int64)
        j = j[j != i]
        G1 = float(t["G"][i]); G2 = np.asarray(t["G"][j], float)
        j = j[(G2 > G1) | ((G2 == G1) & (j > i))]
        hh = haversine(l[i], b[i], l[j], b[j])
        j = j[(hh >= h_in) & (hh < h_out)]
        a1 = {k: np.full(j.size, float(t[k][i])) for k in COLS}; a2 = {k: np.asarray(t[k][j], float) for k in COLS}
        ok = unrelated(np.full(j.size, l[i]), np.full(j.size, b[i]), a1, l[j], b[j], a2)
        out.append(set(int(x) for x in j[ok]))
    return out


# ---------------------------------------------------------------- check
def cmd_check(T, pairs_file, out):
    os.makedirs(out, exist_ok=True)
    t = load_table(T); n = t["n"]
    rng = np.random.default_rng(20261123)
    l = np.asarray(t["l"]); b = np.asarray(t["b"])
    groups = [("random", rng.choice(n, 30, replace=False)),
              ("south Galactic pole", np.argpartition(b, 15)[:15]), ("north Galactic pole", np.argpartition(-b, 15)[:15]),
              ("meridian l = 0", rng.choice(np.nonzero((l < 0.02) | (l > 359.98))[0], 20, replace=False)),
              ("Galactic equator", rng.choice(np.nonzero(np.abs(b) < 0.01)[0], 20, replace=False))]
    del l, b
    print("1. grid search against a direct search over the complete star table")
    groups = [(name, np.sort(np.asarray(rows, np.int64))) for name, rows in groups]
    t0 = time.time()
    ref_all = direct_partners(t, np.concatenate([rows for _, rows in groups]))
    print(f"   direct search finished   [{time.time()-t0:.0f} s]", flush=True)
    allok = True; ntest = 0; npairs = 0
    for name, rows in groups:
        ref = ref_all[ntest:ntest + rows.size]
        cap = 2_000_000
        oi = np.empty(cap, np.int64); oj = np.empty(cap, np.int64); oth = np.empty(cap)
        acc = np.zeros((O.N_CELL, O.NQ))
        k = O.core(rows, 0, rows.size, t["l"], t["b"], t["start"], t["nl"], t["off"], t["hb"], t["P"], t["E"], t["G"], t["MUL"], t["MUB"], t["EM"],
                   THMIN, THMAX, NSIG, DEPTH, DV0, False, acc, oi, oj, oth)
        assert k <= cap
        same = True
        for m, i in enumerate(rows):
            same &= set(int(x) for x in oj[:k][oi[:k] == i]) == ref[m]
        nref = sum(len(s) for s in ref)
        same &= (nref == k) and (int(acc[:, 0].sum()) == k)
        allok &= same; ntest += rows.size; npairs += k
        print(f"   {name:22s} primaries {rows.size:3d}   optical pairs: direct {nref:6d}, grid {k:6d}, identical: {same}", flush=True)
    print(f"   total: {ntest} primaries, {npairs} pairs")
    print("2. accumulated normal equations against quad_fit (binaries of the independent selection, 10-80 kAU)")
    d = np.load(pairs_file)
    m = d["sel"] & (d["s"] >= 10000)
    nm, sh, _ = geometry(d["l1"][m], d["b1"][m], d["l2"][m], d["b2"][m])
    ref = quad_fit(nm, sh)
    acc = np.zeros((1, O.NQ))
    O.add_pairs(d["l1"][m], d["b1"][m], d["l2"][m], d["b2"][m], np.zeros(int(m.sum()), np.int64), acc)
    q, cov = fit(acc[0])
    dq = float(np.max(np.abs(q - ref["q"]))); dc = float(np.max(np.abs(cov - ref["cov"])) / np.max(np.abs(ref["cov"])))
    ok2 = (int(acc[0, 0]) == int(m.sum())) and dq < 1e-12 and dc < 1e-10
    allok &= ok2
    print(f"   pairs {int(m.sum())}; Q_zz quad_fit {A_Z @ ref['q']:+.6f}, accumulator {A_Z @ q:+.6f}; largest difference of a component {dq:.1e};"
          f" largest relative difference of the covariance {dc:.1e}; identical: {ok2}")
    print("CHECK:", "PASSED" if allok else "FAILED")
    json.dump(dict(passed=bool(allok), n_primaries=int(ntest), n_pairs=int(npairs), max_diff_q=dq, max_rel_diff_cov=dc),
              open(f"{out}/optical_check.json", "w"), indent=1)
    return allok


# ---------------------------------------------------------------- synthetic sky
def sorted_table(l, b, attr):
    order, start, nl, off, hb = L.make_grid(l, b)
    t = {k: v[order] for k, v in attr.items()}
    t.update(l=l[order], b=b[order], start=start, nl=nl, off=off, hb=hb, n=int(l.size))
    return t, order


def cmd_synthetic(T, out, n_syn=12_000_000, n_inj=3_000_000, seed=20261123, q_inj=-0.2):
    from ind_run import offset_position
    os.makedirs(out, exist_ok=True)
    src = load_table(T); n = src["n"]
    rng = np.random.default_rng(seed)
    full = {k: np.asarray(src[k]) for k in COLS}
    pick = rng.integers(0, n, n_syn)
    attr = {k: full[k][pick] for k in COLS}
    l = rng.uniform(0.0, 360.0, n_syn); b = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_syn)))
    res = dict(n_stars=int(n_syn), n_injected=int(n_inj), q_injected=q_inj, seed=int(seed))
    print(f"synthetic sky: {n_syn} stars at uniformly distributed random positions; parallaxes, proper motions and magnitudes drawn from the star table")
    # 1. uniform sky
    t, order = sorted_table(l, b, attr)
    t0 = time.time()
    acc, k = accumulate(t, np.arange(n_syn, dtype=np.int64), 16)
    q, cov = fit(acc.sum(axis=0))
    chi2 = float(q @ np.linalg.solve(cov, q)); qz = float(A_Z @ q); sz = float(np.sqrt(A_Z @ cov @ A_Z))
    ok1 = chi2 < 20.5
    res["uniform"] = dict(n_pairs=k, q=q.tolist(), sigma=np.sqrt(np.diag(cov)).tolist(), qzz=[qz, sz], chi2=chi2, passed=bool(ok1))
    print(f"1. uniform sky: optical pairs {k}; Q_zz = {qz:+.5f} +/- {sz:.5f}; chi^2 of the five components {chi2:.2f} (limit 20.5): "
          f"{'passed' if ok1 else 'FAILED'}   [{time.time()-t0:.0f} s]", flush=True)
    # 2. injected aligned pairs: E[cos 2 phi] = (3/2) q cos^2 b  <=>  quadrupole Q = q diag(-1/2, -1/2, 1)
    lp = t["l"]; bp = t["b"]
    par = np.sort(rng.choice(n_syn, n_inj, replace=False))
    A = 1.5 * q_inj * np.cos(np.radians(bp[par])) ** 2
    pa = np.empty(n_inj); todo = np.arange(n_inj)
    while todo.size:
        phi = rng.uniform(0.0, 2.0 * np.pi, todo.size); u = rng.uniform(0.0, 1.0, todo.size)
        acc_ = u * (1.0 + 2.0 * np.abs(A[todo])) <= 1.0 + 2.0 * A[todo] * np.cos(2.0 * phi)
        pa[todo[acc_]] = phi[acc_]; todo = todo[~acc_]
    th = np.exp(rng.uniform(np.log(8.0), np.log(THMAX), n_inj)) / O.ARC
    l2, b2 = offset_position(lp[par], bp[par], pa, th)[:2]
    pick2 = rng.integers(0, n, n_inj)
    attr2 = {k: full[k][pick2] for k in COLS}
    a1 = {k: t[k][par].astype(float) for k in COLS}; a2 = {k: attr2[k].astype(float) for k in COLS}
    hh = haversine(lp[par], bp[par], l2, b2)
    okp = unrelated(lp[par], bp[par], a1, l2, b2, a2) & (hh >= np.sin(0.5 * THMIN / O.ARC) ** 2) & (hh < np.sin(0.5 * THMAX / O.ARC) ** 2)
    acc_inj = np.zeros((1, O.NQ))
    O.add_pairs(lp[par][okp], bp[par][okp], l2[okp], b2[okp], np.zeros(int(okp.sum()), np.int64), acc_inj)
    F_inj = O.unpack(acc_inj[0])[2]
    la = np.concatenate([lp, l2]); ba = np.concatenate([bp, b2])
    attra = {k: np.concatenate([t[k], attr2[k]]) for k in COLS}
    del t
    ta, _ = sorted_table(la, ba, attra)
    t0 = time.time()
    acc, k = accumulate(ta, np.arange(ta["n"], dtype=np.int64), 16)
    row = acc.sum(axis=0)
    q, cov = fit(row)
    F_tot = O.unpack(row)[2]
    q_true = q_inj * np.array([-0.5, -0.5, 0.0, 0.0, 0.0])
    q_exp = np.linalg.solve(F_tot, F_inj @ q_true)
    d = q - q_exp
    chi2 = float(d @ np.linalg.solve(cov, d)); qz = float(A_Z @ q); sz = float(np.sqrt(A_Z @ cov @ A_Z)); qe = float(A_Z @ q_exp)
    ok2 = chi2 < 20.5
    res["injection"] = dict(n_pairs=k, n_injected_pairs=int(okp.sum()), q=q.tolist(), q_expected=q_exp.tolist(), sigma=np.sqrt(np.diag(cov)).tolist(),
                            qzz=[qz, sz], qzz_expected=qe, chi2=chi2, passed=bool(ok2))
    print(f"2. injected pairs with Q_zz = {q_inj:+.2f}: {int(okp.sum())} of {k} optical pairs; expected Q_zz = {qe:+.5f}, measured {qz:+.5f} +/- {sz:.5f}"
          f" ({(qz-qe)/sz:+.2f} sigma); chi^2 of the five components against the expectation {chi2:.2f} (limit 20.5): {'passed' if ok2 else 'FAILED'}"
          f"   [{time.time()-t0:.0f} s]")
    res["passed"] = bool(ok1 and ok2)
    print("SYNTHETIC SKY:", "PASSED" if res["passed"] else "FAILED")
    json.dump(res, open(f"{out}/optical_synthetic.json", "w"), indent=1)
    return res["passed"]


# ---------------------------------------------------------------- accumulation on the real star table
def cell_histogram(d, m):
    """Number of binaries per cell (angular separation, magnitude of the fainter star, |b| and magnitude of the primary)."""
    th = d["th"][m]
    it = np.searchsorted(O.TH_EDGES, th, side="right") - 1
    ok = (it >= 0) & (it < O.TH_EDGES.size - 1)
    ig2 = np.clip(np.searchsorted(O.G2_EDGES, d["G2"][m], side="right") - 1, 0, O.G2_EDGES.size - 2)
    ib = np.clip(np.searchsorted(O.B_EDGES, np.abs(d["b1"][m]), side="right") - 1, 0, O.B_EDGES.size - 2)
    ig1 = np.clip(np.searchsorted(O.G1_EDGES, d["G1"][m], side="right") - 1, 0, O.G1_EDGES.size - 2)
    H = np.zeros(O.SHAPE[1:])
    np.add.at(H, (it[ok], ig2[ok], ib[ok], ig1[ok]), 1.0)
    return H


def cmd_run(T, pairs_file, out):
    for f in ["optical_check.json", "optical_synthetic.json"]:
        if not json.load(open(f"{out}/{f}"))["passed"]:
            raise SystemExit(f"{f}: validation not passed - no measurement")
    t = load_table(T); n = t["n"]
    d = np.load(pairs_file)
    sel = d["sel"]; s = d["s"]
    m_main = sel & (s >= 10000); m_ctrl = sel & (s < 10000)
    sid = np.load(f"{T}/sid.npy")
    o = np.argsort(sid, kind="stable"); ss = sid[o]; del sid

    def rows(ids):
        k = np.searchsorted(ss, ids)
        assert np.all(ss[k] == ids)
        return np.sort(o[k]).astype(np.int64)

    c_main = rows(d["id1"][m_main]); c_ctrl = rows(d["id1"][m_ctrl])
    del o, ss
    print(f"star table: {n} stars; optical pairs: {THMIN:.0f}\" <= theta < {THMAX:.0f}\", unrelated by parallax ({NSIG:.0f} sigma, {DEPTH:.0f} pc)"
          f" or proper motion ({NSIG:.0f} sigma, {DV0:.0f} km/s)")
    res = {}
    for name, cen, nblock, lab in [("main", c_main, 16, "T1: primaries of the 10-80 kAU binaries as centres"),
                                   ("ctrl", c_ctrl, 16, "T1: primaries of the 2-10 kAU binaries as centres"),
                                   ("all", np.arange(n, dtype=np.int64), 32, "T2: all stars as centres")]:
        t0 = time.time()
        acc, k = accumulate(t, cen, nblock)
        res["acc_" + name] = acc
        N = acc[:, 0].reshape(O.SHAPE)
        print(f"{lab}: centres {cen.size}, optical pairs {k}   [{time.time()-t0:.0f} s]")
        print("   by angular separation (2, 4, 8, 11, 15, 21, 30, 42, 60, 85, 120, 170, 240\"): " + " ".join(str(int(x)) for x in N.sum(axis=(0, 2, 3, 4))), flush=True)
    res["h_main"] = cell_histogram(d, m_main); res["h_ctrl"] = cell_histogram(d, m_ctrl)
    res["n_main"] = int(m_main.sum()); res["n_ctrl"] = int(m_ctrl.sum())
    np.savez_compressed(f"{out}/optical_acc.npz", **res)
    print(f"binaries in the cells (8\" <= theta < 240\"): {int(res['h_main'][2:].sum())} of {res['n_main']} (10-80 kAU),"
          f" {int(res['h_ctrl'][2:].sum())} of {res['n_ctrl']} (2-10 kAU)")
    print("written: optical_acc.npz")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        sys.exit(0 if cmd_check(sys.argv[2], sys.argv[3], sys.argv[4]) else 1)
    elif cmd == "synthetic":
        a = [int(x) for x in sys.argv[4:7]]
        sys.exit(0 if cmd_synthetic(sys.argv[2], sys.argv[3], *a) else 1)
    elif cmd == "run":
        cmd_run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
