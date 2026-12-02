"""
Generates the figures of the paper from the result files (../../results) and, for the figure of the field,
by calling the field calculation directly (../../code/qumond_field.py).

Usage: python3 make_figures.py [results directory]
"""
import sys, os, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
E = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "results")
CODE = os.path.join(here, "..", "..", "code")
OUT = os.path.join(here, "figures"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, CODE)
from wbpa import T_EDGES, T_EPS, eps0

# categorical colours in fixed order (blue, orange, aqua, yellow, magenta), neutral inks for text, axes and grid
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8.8,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
META = {"CreationDate": None, "Creator": None, "Producer": None}       # no creation time: rebuilding gives identical files

def J(name):
    return json.load(open(os.path.join(E, name)))

def T(name):
    return open(os.path.join(E, name), encoding="utf-8").read()

def points(ax, x, y, e, color, marker, label, z=3, ms=6.5):
    ax.errorbar(x, y, yerr=e, fmt="none", ecolor=color, elinewidth=1.3, capsize=0, zorder=z)
    ax.plot(x, y, marker, color=color, ms=ms, mec="white", mew=1.2, ls="none", label=label, zorder=z + 1)

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), metadata=META); plt.close(fig)

F = r"([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)"
XT = [0.1, 0.3, 0.6, 1, 1.5, 2.5, 4, 8]; XTL = ["0.1", "0.3", "0.6", "1", "1.5", "2.5", "4", "8"]

# ------------------------------------------------------------------ external-field test
pil = J("pilot_dr3.json"); sup = J("supplementary.json")
prof = {}
for f in ("template_profiles_A_newton_A_simple_fq0_A_simple_fq1_B_simple_fq0.json", "template_profiles_A_mls_fq0_A_simple_fq0_e13_A_simple_fq025.json",
          "template_profiles_A_simple_2b.json"):
    j = J(f); prof.update({k: (np.array(j["edges"]), np.array(v["eps"])) for k, v in j["res"].items()})
nb = np.array(sup["Z0"]["n"], float); ed = np.array(sup["Z0"]["edges"]); cen_f = np.sqrt(ed[:-1] * ed[1:]); e0f = eps0(cen_f)
amps = [float(np.sum(nb * e0f * v[1]) / np.sum(nb * e0f * e0f)) for k, v in prof.items() if "newton" not in k]
fmin, fmax = min(amps), max(amps)
n_s1 = sum(r["n"] for r in pil["S1_bins"])
fig, ax = plt.subplots(figsize=(6.3, 3.5))
bins = [r["bin"] for r in pil["S1_bins"]]
xc = [np.sqrt(b[0] * b[1]) for b in bins]
pred = np.array([r["pred"] for r in pil["S1_bins"]]) * 1e3
for b, p in zip(bins, pred):
    ax.fill_between(b, [fmin * p] * 2, [fmax * p] * 2, color=ORANGE, alpha=0.14, lw=0, zorder=1)
    ax.plot(b, [p, p], color=ORANGE, lw=2, solid_capstyle="butt", zorder=2)
ax.axhline(0, color=INK2, lw=1.0, zorder=2)
y = np.array([r["X"][0][0] for r in pil["S1_bins"]]) * 1e3; e = np.array([r["X"][0][1] for r in pil["S1_bins"]]) * 1e3
points(ax, xc, y, e, BLUE, "o", "measurement (%s pairs)" % format(n_s1, ","))
ax.plot([], [], color=ORANGE, lw=2, label="MOND prediction (pre-specified template)")
ax.fill_between([], [], [], color=ORANGE, alpha=0.14, lw=0, label="range of all computed variants")
ax.plot([], [], color=INK2, lw=1.0, label="Newtonian prediction")
ax.set_xscale("log"); ax.set_xlim(0.09, 9); ax.set_ylim(-6, 40)
ax.set_xticks(XT); ax.set_xticklabels(XTL); ax.minorticks_off()
ax.set_xlabel("projected separation in units of the MOND radius, $s/r_M$")
ax.set_ylabel(r"alignment with the Galactic centre, $\langle X_x\rangle\times10^3$")
ax.legend(loc="upper left", handlelength=1.8)
save(fig, "fig_maintest.pdf")

# ------------------------------------------------------------------ alignment with the plane as a function of separation
t3 = J("tests2_dr3.json")["T3"]; rp = J("replication_5kpc.json"); ind = J("ind_result.json")
fig, ax = plt.subplots(figsize=(6.3, 3.6))
ax.axvspan(10, 80, color=GRID, alpha=0.55, lw=0, zorder=0)
ax.axhline(0, color=INK2, lw=1.0, zorder=2)
dx = [], [], []
for key, lo, hi in (("s 2-5 kAU", 2, 5), ("s 5-10 kAU", 5, 10), ("s 10-20 kAU", 10, 20), ("s 20-40 kAU", 20, 40), ("s 40-80 kAU", 40, 80), ("s 80-200 kAU", 80, 200)):
    r = t3[key]; dx[0].append(np.sqrt(lo * hi) * 0.90); dx[1].append(r[1]); dx[2].append(r[2])
points(ax, dx[0], np.array(dx[1]) * 1e3, np.array(dx[2]) * 1e3, BLUE, "o", "discovery sample ($d<1$ kpc)")
rx = [], [], []
for key, lo, hi in (("control", 8, 10), ("s10-20", 10, 20), ("s20-40", 20, 40), ("s40-80", 40, 80)):
    r = rp[key]; rx[0].append(np.sqrt(lo * hi) * 1.10); rx[1].append(r[1]); rx[2].append(r[2])
points(ax, rx[0], np.array(rx[1]) * 1e3, np.array(rx[2]) * 1e3, ORANGE, "s", "replication ($d>1$ kpc)", ms=6)
ix = [], [], []
for b in sorted(ind["bins"], key=lambda b_: b_["range_kAU"][0]):
    lo, hi = b["range_kAU"]; ix[0].append(np.sqrt(lo * hi)); ix[1].append(b["qzz_corr"][0]); ix[2].append(b["qzz_corr"][1])
points(ax, ix[0], np.array(ix[1]) * 1e3, np.array(ix[2]) * 1e3, AQUA, "^", "independent selection ($d<1$ kpc)", ms=7)
ax.set_xscale("log"); ax.set_xlim(1.8, 220); ax.set_ylim(-50, 34)
ax.set_xticks([2, 5, 10, 20, 40, 80, 200]); ax.set_xticklabels(["2", "5", "10", "20", "40", "80", "200"]); ax.minorticks_off()
ax.set_xlabel("projected separation $s$ (kAU)")
ax.set_ylabel(r"$Q_{zz}\times10^3$")
ax.text(28.3, 31, "pre-specified range of the replication\nand of the independent selection", ha="center", va="top", color=INK2, fontsize=8.8)
ax.text(2.0, -47, "negative: separation vectors\npreferentially parallel\nto the Galactic plane", color=INK2, fontsize=8.8, va="bottom")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.0, columnspacing=1.2, handletextpad=0.3, borderaxespad=0.2)
save(fig, "fig_separation.pdf")

# ------------------------------------------------------------------ models against the measurement
qb = {tuple(r["bin"]): r for r in J("explore_quad_bins.json")}
def enc(fname):
    blk = T(fname).split("-- selection: bound (E<0)")[1].split("-- selection")[0]; out = {}
    for m in re.finditer(r"x %s-%s: Q_zz = %s ± %s" % (F, F, F, F), blk):
        g = [float(v) for v in m.groups()]; out[(g[0], g[1])] = g[2:]
    return out
eT, eM, eD = enc("enc_tide_big_result.txt"), enc("enc_main_ab_result.txt"), enc("enc_dens3_result.txt")
eG, eU = enc("enc_G_main_ab_result.txt"), enc("enc_G_up_result.txt")
fig, ax = plt.subplots(figsize=(6.3, 3.6))
ax.axhline(0, color=INK2, lw=1.0, zorder=2)
bl = [(1.5, 2.5), (2.5, 4.0), (4.0, 8.0)]; pos = np.arange(3)
ser = [("measurement", [qb[b]["qzz"] for b in bl], INK, "D", -0.325, 6.0), ("tides only", [eT[b] for b in bl], AQUA, "^", -0.195, 7.0),
       ("tides and fly-bys", [eM[b] for b in bl], BLUE, "o", -0.065, 6.5), ("threefold stellar density", [eD[b] for b in bl], ORANGE, "s", 0.065, 6.0),
       ("with molecular clouds", [eG[b] for b in bl], YELLOW, "v", 0.195, 7.0), ("with massive clouds", [eU[b] for b in bl], MAGENTA, "p", 0.325, 7.5)]
for lab, v, c, mk, off, ms in ser:
    v = np.array(v) * 1e3
    points(ax, pos + off, v[:, 0], v[:, 1], c, mk, lab, ms=ms)
ax.set_xticks(pos); ax.set_xticklabels(["1.5 to 2.5", "2.5 to 4", "4 to 8"]); ax.set_xlim(-0.6, 2.6); ax.set_ylim(-27, 6)
ax.grid(axis="x", visible=False)
ax.set_xlabel("projected separation in units of the MOND radius, $s/r_M$ ($r_M\\approx7.7$ kAU)")
ax.set_ylabel(r"$Q_{zz}\times10^3$")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.0, columnspacing=1.4, handletextpad=0.3, borderaxespad=0.2)
save(fig, "fig_models.pdf")

# ------------------------------------------------------------------ anisotropy of the MOND field
from qumond_field import solve_field
sol = solve_field(func="simple", verbose=False)
u, mu, R = sol["u"], sol["mu"], sol["R"]; r = np.exp(u); nu_e, K_e = sol["info"]["nu_e"], sol["info"]["K_e"]
m = (r >= 0.05) & (r <= 300)
axis_even = 0.5 * (R[:, -1] + R[:, 0]); equator = R[:, mu.size // 2]; eta = np.trapezoid(R, mu, axis=1) / 2
fig, ax = plt.subplots(figsize=(6.3, 3.3))
ax.axhline(1, color=INK2, lw=1.0, zorder=2)
ax.plot(r[m], axis_even[m], color=BLUE, lw=2, label="along the axis towards the Galactic centre")
ax.plot(r[m], equator[m], color=ORANGE, lw=2, label="perpendicular to this axis")
ax.plot(r[m], eta[m], color=AQUA, lw=2, label="mean over all directions")
ax.set_xscale("log"); ax.set_xlim(0.05, 300); ax.set_ylim(0.95, 1.7)
ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100, 300]); ax.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30", "100", "300"]); ax.minorticks_off()
ax.set_xlabel("separation in units of the MOND radius, $r/r_M$"); ax.set_ylabel("radial attraction relative to Newton")
for val, lab in ((nu_e, r"$\nu_e$"), (nu_e * (1 + K_e / 3), r"$\nu_e(1+K_e/3)$"), (nu_e * (1 + K_e / 2), r"$\nu_e(1+K_e/2)$")):
    ax.plot([300, 420], [val, val], color=MUTED, lw=0.8, clip_on=False)
    ax.text(450, val, lab + " = %.3f" % val, va="center", ha="left", color=INK2, fontsize=8.8, clip_on=False)
ax.text(0.056, 1.012, "Newton", color=INK2, fontsize=8.8, va="bottom")
ax.legend(loc="upper left", handlelength=1.8)
save(fig, "fig_field.pdf")

# ------------------------------------------------------------------ template and variants
fig, ax = plt.subplots(figsize=(6.3, 3.4))
ax.axhline(0, color=INK2, lw=1.0, zorder=2)
first = True
for k, (edges, eps) in prof.items():
    if not k.endswith("beta=0.0"):
        continue
    cen = np.sqrt(edges[:-1] * edges[1:])
    if "newton" in k:
        ax.plot(cen, eps * 1e3, color=AQUA, lw=1.6, marker="^", ms=4.5, mec="white", mew=0.8, label="Newtonian control calculation (expected 0)", zorder=3)
    elif "2b" in k:
        ax.plot(cen, eps * 1e3, color=ORANGE, lw=1.8, marker="s", ms=4.2, mec="white", mew=0.8, label="direct two-body solution", zorder=3)
    else:
        ax.plot(cen, eps * 1e3, color=MUTED, lw=1.0, label="six variants with the approximation for two bodies" if first else None, zorder=2); first = False
for lo, hi, e in zip(T_EDGES[:-1], T_EDGES[1:], T_EPS):
    ax.plot([lo, hi], [e * 1e3] * 2, color=BLUE, lw=2.4, solid_capstyle="butt", zorder=4)
ax.plot([0.1, 0.6], [0, 0], color=BLUE, lw=2.4, solid_capstyle="butt", zorder=4)
ax.plot([], [], color=BLUE, lw=2.4, label="pre-specified template $\\varepsilon_0$")
hd, lb = ax.get_legend_handles_labels()
order = [lb.index(s) for s in ("pre-specified template $\\varepsilon_0$", "six variants with the approximation for two bodies", "direct two-body solution", "Newtonian control calculation (expected 0)")]
ax.set_xscale("log"); ax.set_xlim(0.1, 8); ax.set_ylim(-4, 27)
ax.set_xticks(XT); ax.set_xticklabels(XTL); ax.minorticks_off()
ax.set_xlabel("projected separation in units of the MOND radius, $s/r_M$"); ax.set_ylabel(r"predicted $\langle X_x\rangle\times10^3$")
ax.legend([hd[i] for i in order], [lb[i] for i in order], loc="upper left", handlelength=1.8)
save(fig, "fig_template.pdf")

# ------------------------------------------------------------------ null test with unrelated pairs of stars
orr = J("optical_result.json")
orows = orr["below"] + orr["by_theta"]
oxc = np.array([np.sqrt(r["range"][0] * r["range"][1]) for r in orows])
oqz = 1e3 * np.array([r["qzz"][0] for r in orows]); oez = 1e3 * np.array([r["qzz"][3] for r in orows])
oqe = 1e3 * np.array([r["qecl"][0] for r in orows]); oee = 1e3 * np.array([r["qecl"][3] for r in orows])
oref, osig, olim = 1e3 * orr["reference"]["qzz_binaries"], 1e3 * orr["reference"]["sigma"], 1e3 * orr["reference"]["limit"]
OXT = [2, 4, 8, 15, 30, 60, 120, 240]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.7, 3.15), gridspec_kw=dict(width_ratios=[1.3, 1.0], wspace=0.36))
a1.axhspan(oref - osig, oref + osig, color=MUTED, alpha=0.28, lw=0, zorder=1); a1.axhline(oref, color=MUTED, lw=1.0, zorder=1)
a1.axhline(0, color=INK2, lw=1.0, zorder=2)
a1.axvline(8, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=2)
points(a1, oxc * 0.965, oqz, oez, BLUE, "o", "axis: Galactic pole ($Q_{zz}$)", ms=6.0)
points(a1, oxc * 1.035, oqe, oee, ORANGE, "s", "axis: ecliptic pole", ms=5.4)
a1.set_xscale("log"); a1.set_xlim(1.7, 290); a1.set_ylim(-15.5, 21.5)
a1.set_xticks(OXT); a1.set_xticklabels([str(v) for v in OXT]); a1.minorticks_off()
a1.set_xlabel("angular separation $\\theta$ (arcsec)"); a1.set_ylabel("quadrupole of unrelated pairs $\\times10^3$")
a1.text(280, oref + osig + 0.7, "binaries, 10 to 80 kAU", color=INK2, fontsize=8.6, ha="right", va="bottom")
a1.text(8.8, -12.9, "limit of the binary sample", color=INK2, fontsize=8.6, ha="left", va="top")
a1.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2)
m8 = oxc > 8
a2.axhspan(-olim, olim, color=MUTED, alpha=0.16, lw=0, zorder=1)
a2.axhline(0, color=INK2, lw=1.0, zorder=2)
points(a2, oxc[m8], oqz[m8], oez[m8], BLUE, "o", None, ms=6.0)
a2.set_xscale("log"); a2.set_xlim(7.2, 270); a2.set_ylim(-3.2, 3.2)
a2.set_xticks(OXT[2:]); a2.set_xticklabels([str(v) for v in OXT[2:]]); a2.minorticks_off()
a2.set_xlabel("angular separation $\\theta$ (arcsec)"); a2.set_ylabel("$Q_{zz}$ of unrelated pairs $\\times10^3$")
a2.text(250, olim - 0.12, "one fifth of the alignment\nof the binaries", color=INK2, fontsize=8.6, ha="right", va="top")
save(fig, "fig_optical.pdf")

# ------------------------------------------------------------------ sketch of the statistic
fig, ax = plt.subplots(figsize=(3.3, 3.0))
ax.set_aspect("equal"); ax.axis("off")
th = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(th), np.sin(th), color=AXIS, lw=0.8)
ax.annotate("", xy=(0, 1.12), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
phi = np.radians(38)
ax.plot([-0.95 * np.sin(phi), 0.95 * np.sin(phi)], [-0.95 * np.cos(phi), 0.95 * np.cos(phi)], color=BLUE, lw=2)
ax.plot([0.95 * np.sin(phi)], [0.95 * np.cos(phi)], "o", color=BLUE, ms=7, mec="white", mew=1.4)
ax.plot([-0.95 * np.sin(phi)], [-0.95 * np.cos(phi)], "o", color=BLUE, ms=7, mec="white", mew=1.4)
a = np.linspace(np.pi / 2 - phi, np.pi / 2, 30); ax.plot(0.42 * np.cos(a), 0.42 * np.sin(a), color=INK2, lw=0.9)
ax.text(0.13, 0.50, r"$\varphi$", color=INK, fontsize=12)
ax.text(0.06, 1.16, "axis $\\hat{e}$ projected\nonto the sky", color=INK2, fontsize=9, va="bottom", ha="left")
ax.text(0.66, 0.80, "star 2", color=INK2, fontsize=9, ha="left"); ax.text(-0.66, -0.84, "star 1", color=INK2, fontsize=9, ha="right")
ax.text(0.40, 0.18, "separation\nvector $\\hat{s}$", color=INK2, fontsize=9, ha="left")
ax.text(0, -1.22, "patch of sky around the pair\n(the line of sight $\\hat{n}$ points into the page)", color=INK2, fontsize=9, ha="center", va="top")
ax.set_xlim(-1.5, 1.7); ax.set_ylim(-1.6, 1.6)
save(fig, "fig_sketch.pdf")
print("figures written:", sorted(os.listdir(OUT)))
