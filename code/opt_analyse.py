"""
Null test with unrelated pairs of stars: orientation measurement (plan of 23 Nov 2026, optical pairs, Sections 4-6).
Run only after `opt_run.py check` and `opt_run.py synthetic` have passed and `opt_run.py run` has written the
accumulated normal equations.

Usage: python3 opt_analyse.py <optical_acc.npz> <output.json>
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opt_lib as O
from ind_lib import AG

accfile, outfile = sys.argv[1], sys.argv[2]
REF, REF_SIG, LIMIT = -0.0104, 0.0019, 0.0021        # alignment of the binaries, its error, one fifth of it
N_MIN = 20                                           # minimum number of optical pairs in a cell used for matching


def axis_coeff(a):
    """Coefficients c with a^T Q a = c . q for the basis of wbpa.quad_fit."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    return np.array([a[0] ** 2 - a[2] ** 2, a[1] ** 2 - a[2] ** 2, 2 * a[0] * a[1], 2 * a[0] * a[2], 2 * a[1] * a[2]])


EPS = np.radians(23.4392911)
ECL_POLE = AG @ np.array([0.0, -np.sin(EPS), np.cos(EPS)])            # north ecliptic pole in Galactic coordinates
C_Z = axis_coeff([0, 0, 1]); C_XY = np.array([1.0, -1.0, 0.0, 0.0, 0.0]); C_ECL = axis_coeff(ECL_POLE)

d = np.load(accfile)
NT, NG2, NB, NG1 = O.SHAPE[1:]
T2 = d["acc_all"].reshape(O.SHAPE + (O.NQ,))                          # region, theta, G2, |b|, G1
T1 = {"main": d["acc_main"].reshape(O.SHAPE + (O.NQ,)), "ctrl": d["acc_ctrl"].reshape(O.SHAPE + (O.NQ,))}
H = {"main": d["h_main"], "ctrl": d["h_ctrl"]}                        # binaries per cell (theta, G2, |b|, G1)
NBIN = {"main": int(d["n_main"]), "ctrl": int(d["n_ctrl"])}
I8 = 2                                                                # first angular bin of the analysis (8")


def estimate(acc, w):
    """Weighted fit.  acc: accumulators (regions, cells, 21); w: weight per cell.  Returns the estimate, its formal
    covariance and the jackknife covariance over the regions."""
    N, rhs, F = O.unpack(acc)
    use = w > 0
    Aw = np.einsum("k,rkab->rab", w, F); rw = np.einsum("k,rka->ra", w, rhs); Bw = np.einsum("k,rkab->rab", w * w, F)
    A = Aw.sum(axis=0); r = rw.sum(axis=0); B = Bw.sum(axis=0)
    q = np.linalg.solve(A, r); Ai = np.linalg.inv(A); cov = 0.5 * Ai @ B @ Ai
    R = acc.shape[0]
    qj = np.array([np.linalg.solve(A - Aw[i], r - rw[i]) for i in range(R)])
    dq = qj - qj.mean(axis=0)
    covj = (R - 1.0) / R * dq.T @ dq
    Nk = N.sum(axis=0)
    n = float(Nk[use].sum()); neff = float((w * Nk).sum() ** 2 / (w * w * Nk).sum())
    return dict(q=q, cov=cov, covj=covj, n=int(round(n)), n_eff=neff)


def comp(e, c):
    v = float(c @ e["q"]); sf = float(np.sqrt(c @ e["cov"] @ c)); sj = float(np.sqrt(c @ e["covj"] @ c))
    return [v, sf, sj, max(sf, sj)]


def pack(e, extra=None):
    r = dict(n=e["n"], n_eff=e["n_eff"], qzz=comp(e, C_Z), dxy=comp(e, C_XY), qecl=comp(e, C_ECL), q=e["q"].tolist(),
             sigma=np.sqrt(np.diag(e["cov"])).tolist())
    if extra:
        r.update(extra)
    return r


def matched(acc, h, mask=None):
    """Fit with weights w_k = f_k / N_k (f_k: fraction of the binaries in cell k, N_k: optical pairs in cell k).
    acc: (regions, ..., 21) and h: (...) with identical cell axes; mask selects the cells (default: all)."""
    R = acc.shape[0]
    a = acc.reshape(R, -1, O.NQ); f = h.reshape(-1).astype(float).copy()
    if mask is not None:
        f[~mask.reshape(-1)] = 0.0
    Nk = a[:, :, 0].sum(axis=0)
    tot = f.sum()
    use = (f > 0) & (Nk >= N_MIN)
    if not use.any():
        return None
    w = np.where(use, f / np.maximum(Nk, 1.0), 0.0)
    return pack(estimate(a, w), dict(represented=float(f[use].sum() / tot), n_binaries=int(round(tot))))


def unweighted(acc, mask=None):
    R = acc.shape[0]
    a = acc.reshape(R, -1, O.NQ)
    w = np.ones(a.shape[1]) if mask is None else mask.reshape(-1).astype(float)
    if a[:, w > 0, 0].sum() == 0:
        return None
    return pack(estimate(a, w))


def line(lab, r, key="qzz", n=True):
    if r is None:
        return f"  {lab:46s} no optical pairs"
    v, sf, sj, s = r[key]
    txt = f"  {lab:46s}"
    if n:
        txt += f" N = {r['n']:10d}"
    return txt + f"   {v:+.5f} +/- {s:.5f}  (formal {sf:.5f}, jackknife {sj:.5f}; {v/s:+.1f} sigma)"


def sel_theta(lo=I8, hi=NT):
    m = np.zeros((NT, NG2, NB, NG1), bool); m[lo:hi] = True
    return m


out = dict(reference=dict(qzz_binaries=REF, sigma=REF_SIG, limit=LIMIT), cells=dict(theta=O.TH_EDGES.tolist(), G2=O.G2_EDGES.tolist(),
           b=O.B_EDGES.tolist(), G1=O.G1_EDGES.tolist(), regions=O.N_REG, n_min=N_MIN))
print("Optical pairs: orientation quadrupole (Q_zz unless stated otherwise)")
n2 = int(round(T2[..., 0].sum())); n2a = int(round(T2[:, I8:, ..., 0].sum()))
print(f"T2: {n2} optical pairs with 2\" <= theta < 240\", of which {n2a} with theta >= 8\"")
out["n_T2"] = n2; out["n_T2_8"] = n2a

# ---- primary quantity: T2 with weights matched to the 10-80 kAU binaries
prim = matched(T2, H["main"], sel_theta())
merged = False
if prim["represented"] < 0.99:                                          # plan, Section 4: merge the bins of the primary magnitude
    prim = matched(T2.sum(axis=4), H["main"].sum(axis=3), sel_theta().any(axis=3)); merged = True
prim["g1_bins_merged"] = merged
out["T2_main"] = prim
print("primary quantity (T2, weights matched to the 10-80 kAU binaries in angular separation, magnitudes and latitude)")
print(line("T2 matched to the binaries, 8\"-240\"", prim))
print(f"      fraction of the binaries represented by the cells used: {prim['represented']:.4f}; effective number of pairs {prim['n_eff']:.3g}")
q, s = prim["qzz"][0], prim["qzz"][3]
if abs(q) + 2 * s <= LIMIT:
    outcome = "A"
elif abs(q) - 2 * s > LIMIT:
    outcome = "B"
else:
    outcome = "C"
text = {"A": "no alignment of unrelated pairs", "B": "alignment of unrelated pairs present", "C": "undecided"}[outcome]
out["decision"] = dict(outcome=outcome, text=text, bound=abs(q) + 2 * s, fraction_of_signal=(abs(q) + 2 * s) / abs(REF),
                       corrected_binaries=[REF - q, float(np.hypot(REF_SIG, s))])
print(f"  decision rule: |q| + 2 sigma = {abs(q) + 2 * s:.5f} (limit {LIMIT});  |q| - 2 sigma = {abs(q) - 2 * s:+.5f}   ->  OUTCOME {outcome}: {text}")
print(f"      upper bound on an alignment of unrelated pairs: {100 * (abs(q) + 2 * s) / abs(REF):.1f} per cent of the alignment of the binaries")

# ---- consistency test: T1
print("consistency test (T1: optical pairs around the primaries of the binaries; weights matched in angular separation and magnitude of the fainter star)")
for name, lab in [("main", "T1, primaries of the 10-80 kAU binaries"), ("ctrl", "T1, primaries of the 2-10 kAU binaries")]:
    a = T1[name].sum(axis=(3, 4)); h = H[name].sum(axis=(2, 3))
    m = np.zeros((NT, NG2), bool); m[I8:] = True
    r = matched(a, h, m)
    r["n_all"] = int(round(T1[name][..., 0].sum()))
    r["from_zero_sigma"] = r["qzz"][0] / r["qzz"][3]; r["from_reference_sigma"] = (r["qzz"][0] - REF) / r["qzz"][3]
    out["T1_" + name] = r
    print(line(lab, r))
    print(f"      distance from zero {r['from_zero_sigma']:+.2f} sigma, from {REF} {r['from_reference_sigma']:+.2f} sigma; represented {r['represented']:.4f}")
    out["T1_" + name + "_unweighted"] = unweighted(T1[name].sum(axis=(3, 4)), m)
    print(line("   same, unweighted", out["T1_" + name + "_unweighted"]))

# ---- quantities without a decision attached
print("further quantities (no decision attached)")
out["T2_ctrl"] = matched(T2, H["ctrl"], sel_theta())
print(line("T2 matched to the 2-10 kAU binaries", out["T2_ctrl"]))
out["T2_unweighted"] = unweighted(T2, sel_theta())
print(line("T2 unweighted, 8\"-240\"", out["T2_unweighted"]))
print("Q_xx - Q_yy")
for k, lab in [("T2_main", "T2 matched to the 10-80 kAU binaries"), ("T1_main", "T1, primaries of the 10-80 kAU binaries"), ("T2_unweighted", "T2 unweighted")]:
    print(line(lab, out[k], "dxy"))
print("component along the ecliptic pole")
for k, lab in [("T2_main", "T2 matched to the 10-80 kAU binaries"), ("T2_unweighted", "T2 unweighted")]:
    print(line(lab, out[k], "qecl"))

print("T2 in bins (weights matched to the 10-80 kAU binaries in the remaining variables)")
out["by_theta"] = []
for i in range(I8, NT):
    r = matched(T2, H["main"], sel_theta(i, i + 1))
    if r is None:
        continue
    r["range"] = [float(O.TH_EDGES[i]), float(O.TH_EDGES[i + 1])]
    out["by_theta"].append(r)
    print(line(f"theta {O.TH_EDGES[i]:5.0f}-{O.TH_EDGES[i+1]:3.0f}\"  (binaries {r['n_binaries']:6d})", r))
out["by_theta_coarse"] = []
for lo, hi in [(2, 4), (4, 6), (6, 8), (8, 10), (10, 12)]:
    r = matched(T2, H["main"], sel_theta(lo, hi))
    if r is None:
        continue
    r["range"] = [float(O.TH_EDGES[lo]), float(O.TH_EDGES[hi])]
    out["by_theta_coarse"].append(r)
    print(line(f"theta {O.TH_EDGES[lo]:5.0f}-{O.TH_EDGES[hi]:3.0f}\"  (binaries {r['n_binaries']:6d})", r))
out["by_b"] = []
for i in range(NB):
    m = sel_theta(); m[:, :, np.arange(NB) != i, :] = False
    r = matched(T2, H["main"], m)
    if r is None:
        continue
    r["range"] = [float(O.B_EDGES[i]), float(min(O.B_EDGES[i + 1], 90.0))]
    out["by_b"].append(r)
    print(line(f"|b| {O.B_EDGES[i]:2.0f}-{min(O.B_EDGES[i+1], 90):2.0f} deg  (binaries {r['n_binaries']:6d})", r))
out["by_G2"] = []
for i in range(NG2):
    m = sel_theta(); m[:, np.arange(NG2) != i] = False
    r = matched(T2, H["main"], m)
    if r is None:
        continue
    r["range"] = [float(max(O.G2_EDGES[i], 0.0)), float(min(O.G2_EDGES[i + 1], 19.0))]
    out["by_G2"].append(r)
    print(line(f"fainter star G {r['range'][0]:4.1f}-{r['range'][1]:4.1f}  (binaries {r['n_binaries']:6d})", r))
out["by_G1"] = []
for i in range(NG1):
    m = sel_theta(); m[:, :, :, np.arange(NG1) != i] = False
    r = matched(T2, H["main"], m)
    if r is None:
        continue
    r["range"] = [float(max(O.G1_EDGES[i], 0.0)), float(min(O.G1_EDGES[i + 1], 19.0))]
    out["by_G1"].append(r)
    print(line(f"primary G {r['range'][0]:4.1f}-{r['range'][1]:4.1f}  (binaries {r['n_binaries']:6d})", r))
out["by_hemisphere"] = []
for lab, sl in [("b < 0", slice(0, O.N_SEC)), ("b > 0", slice(O.N_SEC, O.N_REG))]:
    r = matched(T2[sl], H["main"], sel_theta()); r["label"] = lab
    out["by_hemisphere"].append(r)
    print(line(f"primary at {lab}", r))
print("T1 (primaries of the 10-80 kAU binaries) in bins of angular separation (weights matched in the magnitude of the fainter star)")
out["T1_by_theta"] = []
for lo, hi in [(2, 4), (4, 6), (6, 8), (8, 10), (10, 12)]:
    m = np.zeros((NT, NG2), bool); m[lo:hi] = True
    r = matched(T1["main"].sum(axis=(3, 4)), H["main"].sum(axis=(2, 3)), m)
    if r is None:
        continue
    r["range"] = [float(O.TH_EDGES[lo]), float(O.TH_EDGES[hi])]
    out["T1_by_theta"].append(r)
    print(line(f"theta {O.TH_EDGES[lo]:5.0f}-{O.TH_EDGES[hi]:3.0f}\"  (binaries {r['n_binaries']:6d})", r))
print("below the limit of the binary sample (unweighted)")
out["below"] = []
for i in range(I8):
    r = unweighted(T2, sel_theta(i, i + 1))
    if r is None:
        continue
    r["range"] = [float(O.TH_EDGES[i]), float(O.TH_EDGES[i + 1])]
    out["below"].append(r)
    print(line(f"theta {O.TH_EDGES[i]:5.0f}-{O.TH_EDGES[i+1]:3.0f}\"", r))
json.dump(out, open(outfile, "w"), indent=1)
