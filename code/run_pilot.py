"""
Orientation test of wide binaries - evaluation exactly as laid down in the pre-specified analysis plan.
Usage: python3 -I run_pilot.py <wb_prepared.npz> <wb_shift_prepared.npz> <output.json>
"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from wbpa import *

main_f, shift_f, out_f = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(main_f)
x, R, th, dist = d["x"], d["R"], d["theta_arcsec"], d["dist"]
nm, shat = d["nm"].astype(float), d["shat"].astype(float)
res = {}

def report_bins(sel, label):
    print(f"\n--- {label}: N = {int(sel.sum())} ---")
    print("  x bin        N       <X_x> (GC)          <X_y> (rotation)     <X_z> (north pole)  QUMOND expectation <X_x>")
    rows = []
    for lo, hi in SBINS:
        m = sel & (x >= lo) & (x < hi)
        if m.sum() < 50:
            continue
        v = [mean_X(nm[m], shat[m], ax) for ax in AX.values()]
        pred = float(np.mean(eps0(x[m])))
        rows.append(dict(bin=[lo, hi], n=int(m.sum()), X=[[float(a), float(b)] for a, b in v], pred=pred))
        print(f"  {lo:3.1f}-{hi:3.1f} {int(m.sum()):8d}  " + "  ".join(f"{a:+.5f} ± {b:.5f}" for a, b in v) + f"    {pred:+.5f}")
    return rows

def report_amp(sel, label, boot=True):
    out = {}
    print(f"  Amplitudes ({label}; A = 1: QUMOND minimum prediction, A = 0: Newton):")
    for name, ax in AX.items():
        A, sig = amplitude(nm[sel], shat[sel], x[sel], ax)
        sb = bootstrap_amp(nm[sel], shat[sel], x[sel], ax) if boot else float("nan")
        out[name] = [float(A), float(sig), float(sb)]
        print(f"    axis {name:24s}: A = {A:+.3f} ± {sig:.3f} (bootstrap ± {sb:.3f})  -> {A/sig:+.1f} sigma from 0, {(A-(1.0 if name.startswith('x') else -0.5))/sig:+.1f} sigma from QUMOND")
    return out

# ================= main sample S1 =================
S1 = (R < 0.1) & (th >= 8.0) & (x >= 0.1) & (x < 8.0)
res["S1_bins"] = report_bins(S1, "MAIN SAMPLE S1 (R<0.1, theta>=8\", 0.1<=x<8)")
res["S1_amp"] = report_amp(S1, "S1")
m = S1 & (x >= 0.6)
qf = quad_fit(nm[m], shat[m], w=eps0(x[m]) / W_REF)
l, b = vec2lb(qf["eigvec"][:, 2])
sigq = np.sqrt(np.diag(qf["cov"]))
print("  Free quadrupole fit (x>=0.6, weight = template): QUMOND expects Q_xx=+0.040, Q_yy=-0.020, others 0")
print("    Q_xx, Q_yy, Q_xy, Q_xz, Q_yz = " + ", ".join(f"{a:+.4f}±{s:.4f}" for a, s in zip(qf["q"], sigq)))
print(f"    eigenvalues {np.round(qf['eigval'], 4)}, principal axis (l,b) = ({l:.1f}, {b:.1f}), chi2 against isotropy = {qf['chi2']:.1f} for 5 degrees of freedom")
res["S1_quad"] = dict(q=qf["q"].tolist(), sig=sigq.tolist(), eig=qf["eigval"].tolist(), axis_lb=[l, b], chi2=qf["chi2"])

# ================= control tests =================
print("\n================ CONTROL TESTS ================")
# C2: close pairs
C2 = (R < 0.1) & (th >= 8.0) & (x >= 0.1) & (x < 0.6)
v = [mean_X(nm[C2], shat[C2], ax) for ax in AX.values()]
print(f"C2 close pairs (x<0.6, theta>=8\"): N={int(C2.sum())}: " + "  ".join(f"{a:+.5f} ± {b:.5f}" for a, b in v))
res["C2"] = [[float(a), float(b)] for a, b in v]
C2b = (R < 0.1) & (x >= 0.1) & (x < 0.6)
v = [mean_X(nm[C2b], shat[C2b], ax) for ax in AX.values()]
print(f"C2b close pairs without angular cut: N={int(C2b.sum())}: " + "  ".join(f"{a:+.5f} ± {b:.5f}" for a, b in v))
res["C2b"] = [[float(a), float(b)] for a, b in v]
# C3: control sample matched in angular separation
sig_sel = S1 & (x >= 1.5); con_sel = (R < 0.1) & (th >= 8.0) & (x >= 0.1) & (x < 0.6)
edges = np.logspace(np.log10(8), np.log10(600), 13)
hs, _ = np.histogram(th[sig_sel], edges); hc, _ = np.histogram(th[con_sel], edges)
ib = np.clip(np.searchsorted(edges, th[con_sel], side="right") - 1, 0, 11)
wc = np.where(hc[ib] > 0, hs[ib] / np.maximum(hc[ib], 1), 0.0)
v = [mean_X(nm[con_sel], shat[con_sel], ax, w=wc) for ax in AX.values()]
neff = wc.sum() ** 2 / np.sum(wc ** 2)
print(f"C3 control with the angular-separation distribution of the signal sample (x<0.6 reweighted, N_eff={neff:.0f}): " + "  ".join(f"{a:+.5f} ± {b:.5f}" for a, b in v))
res["C3"] = [[float(a), float(b)] for a, b in v]
# C5: sub-samples
print("C5 sub-samples (amplitude A_x, axis towards the Galactic centre):")
l_g, b_g, ecl = d["l"], d["b"], d["ecl_lat"]
subs = {"R<0.01": R < 0.01, "d<500 pc": dist < 500, "d<300 pc": dist < 300, "d>=500 pc": dist >= 500,
        "|b|>=30": np.abs(b_g) >= 30, "|b|<30": np.abs(b_g) < 30, "b>0": b_g > 0, "b<0": b_g < 0,
        "l<180": l_g < 180, "l>=180": l_g >= 180, "|ecl. latitude|<30": np.abs(ecl) < 30, "|ecl. latitude|>=30": np.abs(ecl) >= 30,
        "MS+MS only": d["btype"] == "MSMS", "Sigma18 < median": d["Sigma18"] < np.nanmedian(d["Sigma18"][S1]),
        "total mass < 1.2": d["mtot"] < 1.2, "total mass >= 1.2": d["mtot"] >= 1.2,
        "theta >= 20\"": th >= 20, "no angular cut": np.ones(x.size, bool)}
res["C5"] = {}
for k, s in subs.items():
    base = (R < 0.1) & (x >= 0.1) & (x < 8.0) & ((th >= 8.0) if k != "no angular cut" else True)
    mm = base & s
    A, sig = amplitude(nm[mm], shat[mm], x[mm], (1, 0, 0))
    res["C5"][k] = [int(mm.sum()), float(A), float(sig)]
    print(f"    {k:22s} N={int(mm.sum()):7d}  A_x = {A:+.3f} ± {sig:.3f}")
# C4: axis scan
import healpy as hp
npix = hp.nside2npix(4)
vx, vy, vz = hp.pix2vec(4, np.arange(npix))
amps = np.array([amplitude(nm[S1], shat[S1], x[S1], (vx[i], vy[i], vz[i]))[0] for i in range(npix) if vz[i] >= 0])
A_gc, sig_gc = amplitude(nm[S1], shat[S1], x[S1], (1, 0, 0))
print(f"C4 axis scan ({amps.size} independent directions): scatter of the amplitudes = {amps.std():.3f}, min = {amps.min():+.3f}, max = {amps.max():+.3f}; "
      f"fraction of axes with a larger amplitude than the GC axis: {np.mean(amps > A_gc):.2f}")
res["C4"] = dict(std=float(amps.std()), min=float(amps.min()), max=float(amps.max()), frac_above_gc=float(np.mean(amps > A_gc)))
for name, ax in {"north celestial pole (equatorial)": hp.Rotator(coord=["C", "G"])(0.0, 0.0, 1.0),
                 "north ecliptic pole": hp.Rotator(coord=["E", "G"])(0.0, 0.0, 1.0)}.items():
    A, sig = amplitude(nm[S1], shat[S1], x[S1], ax)
    print(f"    axis {name:30s}: A = {A:+.3f} ± {sig:.3f}")
    res["C4_" + name] = [float(A), float(sig)]

# C1: chance pairs (shifted catalogue)
try:
    s = np.load(shift_f)
    xs, ths = s["x"], s["theta_arcsec"]; nms, shs = s["nm"].astype(float), s["shat"].astype(float)
    ms = (ths >= 8.0) & (xs >= 0.1) & (xs < 8.0) & s["good_shift"]
    print(f"C1 chance pairs (shifted catalogue, theta>=8\", 0.1<=x<8): N={int(ms.sum())}")
    res["C1"] = {}
    for name, ax in AX.items():
        A, sig = amplitude(nms[ms], shs[ms], xs[ms], ax)
        res["C1"][name] = [float(A), float(sig)]
        print(f"    axis {name:24s}: A = {A:+.3f} ± {sig:.3f}")
    for lo, hi in SBINS:
        mm = ms & (xs >= lo) & (xs < hi)
        if mm.sum() > 50:
            v = [mean_X(nms[mm], shs[mm], ax) for ax in AX.values()]
            print(f"    x {lo}-{hi}: N={int(mm.sum()):7d} " + "  ".join(f"{a:+.5f} ± {b:.5f}" for a, b in v))
except Exception as e:
    print("C1 not possible:", e)

# ================= secondary test: velocity against orientation =================
print("\n================ SECONDARY TEST: VELOCITY ================")
vt, e_vt = d["vt"], d["e_vt"]
V = (R < 0.1) & (th >= 8.0) & (dist < 300) & (d["ruwe1"] < 1.4) & (d["ruwe2"] < 1.4) & (e_vt < 0.3) & (vt < 3.0) & (vt > 0)
Xx, _ = X_axis(nm, shat, (1, 0, 0))
res["V"] = []
for lo, hi in [(0.1, 0.6), (0.6, 1.5), (1.5, 8.0)]:
    m = V & (x >= lo) & (x < hi)
    lv = np.log(vt[m]); xc = Xx[m] - Xx[m].mean()
    bfit = np.sum(xc * (lv - lv.mean())) / np.sum(xc ** 2)
    sb = lv.std() / np.sqrt(np.sum(xc ** 2))
    res["V"].append(dict(bin=[lo, hi], n=int(m.sum()), slope=float(bfit), sig=float(sb), med_vt=float(np.median(vt[m]))))
    print(f"  x {lo}-{hi}: N={int(m.sum()):6d}, median vtilde = {np.median(vt[m]):.3f}, slope b = {bfit:+.3f} ± {sb:.3f}")
json.dump(res, open(out_f, "w"), indent=1)
