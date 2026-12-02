"""
Generates all numbers and tables of the paper from the result files (../../results):
    numbers.tex              LaTeX macros for every measured number quoted in the text
    tab_*.tex                tables
    numbers_log.json         the same values in machine-readable form
No measured number in the paper is typed by hand.

Usage: python3 make_numbers.py [results directory]
"""
import sys, os, re, json, math
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
E = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "results")
CODE = os.path.join(here, "..", "..", "code")
sys.path.insert(0, CODE)
from wbpa import T_EDGES, T_EPS, eps0

M = {}        # macro name -> LaTeX text
P = {}        # macro name -> value(s) for the log

def J(name):
    return json.load(open(os.path.join(E, name)))

def T(name, sub=None):
    return open(os.path.join(E if sub is None else os.path.join(E, sub), name), encoding="utf-8").read()

def num(v, nd, sign=False):
    return "\\num{%s}" % (("%+.*f" if sign else "%.*f") % (nd, v))

def cnt(n):
    return "\\num{%d}" % int(n)

def pm(v, e, nd, sign=True):
    return "\\ensuremath{%s\\pm%s}" % (num(v, nd, sign), num(e, nd))

def put(name, tex, val):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in M, "duplicate: " + name
    M[name] = tex; P[name] = val

def put_pm(name, v, e, nd, sign=True):
    put(name, pm(v, e, nd, sign), [float(v), float(e)])

def put_num(name, v, nd, sign=False):
    put(name, num(v, nd, sign), float(v))

def put_cnt(name, n):
    put(name, cnt(n), int(n))

def grab(text, pattern, n=None, flags=0):
    """first match; returns the groups as numbers"""
    m = re.search(pattern, text, flags)
    assert m, "pattern not found: " + pattern
    g = [float(x) for x in m.groups()]
    if n is not None:
        assert len(g) == n
    return g

F = r"([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)"     # number

def tex_table(path, rows):
    open(os.path.join(here, path), "w", encoding="utf-8").write("\n".join(rows) + "\n")

def x1000(v, e, nd=1):
    return "\\ensuremath{%s\\pm%s}" % (num(1000 * v, nd, True), num(1000 * e, nd))

def binlabel(lo, hi, nd=1):
    return "%s--%s" % ("%.*f" % (nd, lo), "%.*f" % (nd, hi))

# =========================================================================================
# 1  data and preparation
# =========================================================================================
t = T("prep_data_log.txt")
put_cnt("NCat", grab(t, r"pairs in the catalogue: (\d+)")[0])
put("MatrixDev", "\\num{%.1e}" % grab(t, r"max\. deviation \[arcsec\] = " + F)[0], grab(t, r"max\. deviation \[arcsec\] = " + F)[0])
put_num("SepRatio", grab(t, r"\(median ratio\): " + F)[0], 5)
put_num("MedianMass", grab(t, r"median total mass \(R<0\.1\): " + F)[0], 2)
put_num("MedianRM", grab(t, r"median r_M \[kAU\]: " + F)[0], 2)
put_cnt("NRsmall", grab(t, r"R<0\.1\s+total\s+(\d+)")[0])
put_cnt("MassNodes", grab(t, r"mass table: (\d+) nodes")[0])
t = T("prep_shift_log.txt")
put_cnt("NShift", grab(t, r"pairs in the catalogue: (\d+)")[0])
put_num("ShiftRecon", 100 * grab(t, r"fraction of reconstructed pairs: " + F)[0], 2)
t = T("replication_5kpc_log.txt")
put_cnt("NShariat", grab(t, r"rows: (\d+)")[0])
put_cnt("NFarBase", grab(t, r"angular separation >= 8\": (\d+)")[0])
t = T("crosscheck_ps2023_log.txt")
put_cnt("NPS", grab(t, r"pairs: (\d+)")[0])

# =========================================================================================
# 2  prediction: field, orbits, template
# =========================================================================================
t = T("qumond_field_log.txt")
for tag, nm in (("simple", "S"), ("mls", "M")):
    g = grab(t, r"\[%s\] g_e=%s: g_Ne=%s, nu_e=%s, K_e=%s" % (tag, F, F, F, F))
    put_num("gNe" + nm, g[1], 5); put_num("nue" + nm, g[2], 5); put_num("Ke" + nm, g[3], 5, True)
    put_num("Boost" + nm, g[2] * (1 + g[3] / 3), 4)
    put_num("EqAxis" + nm, 1 + g[3] / 2, 4)
# asymptotic table (simple interpolating function) and angle-averaged boost
blk = t.split("[mls]")[0]
rows = []
for m in re.finditer(r"r=\s*%s: R\(axis\)=%s \(expected %s\), R\(equator\)=%s \(expected %s\), T\(mu=0\.5\)=%s \(expected %s\)" % (F, F, F, F, F, F, F), blk):
    g = [float(v) for v in m.groups()]
    rows.append("%s & %s & %s & %s \\\\" % (num(g[0], 0), num(g[1], 4), num(g[3], 4), num(g[5], 4, True)))
    expect = (g[2], g[4], g[6])
rows.append("\\midrule")
rows.append("$\\infty$ (analytic) & %s & %s & %s \\\\" % (num(expect[0], 4), num(expect[1], 4), num(expect[2], 4, True)))
tex_table("tab_asymptotic.tex", rows)
rows = []
for m in re.finditer(r"r/r_M=\s*%s: eta=%s\s+axis=%s\s+anti-axis=%s\s+equator=%s" % (F, F, F, F, F), blk):
    g = [float(v) for v in m.groups()]
    rows.append("%s & %s & %s & %s & %s \\\\" % (num(g[0], 2), num(g[1], 4), num(g[2], 4), num(g[3], 4), num(g[4], 4)))
tex_table("tab_eta.tex", rows)
t = T("check_field_log.txt")
sf = grab(t, r"self-force \(expected 0\): " + F)[0]
put("SelfForce", "\\num{%.1e}" % sf, sf)
g = grab(t, r"total phantom mass: %s\s+expected nu_e\(1\+K_e/3\)-1 = %s" % (F, F))
put_num("PhantomNum", g[0], 5); put_num("PhantomAna", g[1], 5)
put_num("PhantomDipole", grab(t, r"phantom dipole moment p: " + F)[0], 3, True)
# convergence table
rows = []; worst = 0.0; worst_sing = 0.0
for m in re.finditer(r"\(\s*%s,\s*%s\) R=%s T=%s \|(.*)" % (F, F, F, F), t):
    r_, mu_, R_, T_ = [float(v) for v in m.groups()[:4]]
    devs = [abs(float(v)) for v in re.findall(r"d[RT]=" + F, m.group(5))]
    sing = abs(r_ - 0.935) < 1e-3 or (abs(r_ - 1.0) < 1e-3 and abs(mu_ - 1.0) < 1e-3)
    if sing:
        worst_sing = max(worst_sing, max(devs))
    else:
        worst = max(worst, max(devs))
    rows.append("%s & %s & %s & %s & \\num{%.0e} \\\\" % (num(r_, 3), num(mu_, 2, True), num(R_, 5), num(T_, 5, True), max(devs)))
tex_table("tab_convergence.tex", rows)
put("ConvMax", "\\num{%.0e}" % worst, worst); put("ConvSing", "\\num{%.1f}" % worst_sing, worst_sing)

# energy error of the orbit integration (run logs)
t = "\n".join(l for l in T("log_A.txt").splitlines() if not l.startswith(("A_newton", "A_simple_2b")))      # runs with a tabulated potential
dE = [(float(a), float(b)) for a, b in re.findall(r"\|dE\| median/99%: " + F + r" " + F, t)]
assert len(dE) >= 3
put("dEmed", "\\num{%.1e}" % max(d_[0] for d_ in dE), max(d_[0] for d_ in dE)); put("dEnn", "\\num{%.0e}" % max(d_[1] for d_ in dE), max(d_[1] for d_ in dE))

# median of the scaled velocity
sN = J("simstats_A_newton.json")["all"]; sQ = J("simstats_A_simple_fq0.json")["all"]
put_num("vtNewton", np.mean([r["med_v"] for r in sN]), 3)
put_num("vtMond", np.mean([r["med_v"] for r in sQ if r["sbin"][0] >= 2.5]), 3)
put_num("vtRatio", np.mean([r["med_v"] for r in sQ if r["sbin"][0] >= 2.5]) / np.mean([r["med_v"] for r in sN]), 2)
put_num("SlopeMond", np.mean([r["slope_b"] for r in sQ if r["sbin"][0] >= 2.5]), 2, True)
rows = []
for a, b in zip(sN, sQ):
    rows.append("%s & %s & %s & %s & %s \\\\" % (binlabel(*a["sbin"]), num(a["med_v"], 3), num(b["med_v"], 3), num(1000 * b["meanX"], 1, True), num(b["slope_b"], 3, True)))
tex_table("tab_orbits.tex", rows)

# template and variants
rows = []
for lo, hi, e in zip(T_EDGES[:-1], T_EDGES[1:], T_EPS):
    rows.append("%s & %s \\\\" % (binlabel(lo, hi, 2), num(e, 4)))
tex_table("tab_template.tex", rows)
pil = J("pilot_dr3.json")
prof = {}
for f in ("template_profiles_A_newton_A_simple_fq0_A_simple_fq1_B_simple_fq0.json", "template_profiles_A_mls_fq0_A_simple_fq0_e13_A_simple_fq025.json", "template_profiles_A_simple_2b.json"):
    j = J(f); prof.update({k: (np.array(j["edges"]), np.array(v["eps"])) for k, v in j["res"].items()})
# amplitude of a variant relative to the template, as the amplitude estimator would measure it on the data sample:
# A = Sum_b n_b eps0_b eps_b / Sum_b n_b eps0_b^2, with n_b = number of pairs of the main sample in bin b (supplementary.json, Z0)
Z0 = J("supplementary.json")["Z0"]
def rel_amp(edges, eps):
    assert np.allclose(edges, Z0["edges"])
    nb = np.array(Z0["n"], float); cen = np.sqrt(edges[:-1] * edges[1:]); e0 = eps0(cen)
    return float(np.sum(nb * e0 * eps) / np.sum(nb * e0 * e0))
names = {"A_simple_fq0": "simple, equal masses ($f_q=0$)", "A_simple_fq1": "simple, test particle ($f_q=1$)",
         "A_simple_fq025": "simple, $f_q=0.25$", "B_simple_fq0": "as row 1, field axis co-rotating with the Galaxy",
         "A_mls_fq0": "McGaugh et al., equal masses ($f_q=0$)", "A_simple_fq0_e13": "as row 1, superthermal eccentricities",
         "A_simple_2b": "simple, equal masses, direct two-body solution", "A_newton": "Newton (control, expected 0)"}
rows = []; allv = []
for tag in ("A_simple_fq0", "A_simple_fq1", "A_simple_fq025", "B_simple_fq0", "A_mls_fq0", "A_simple_fq0_e13", "A_simple_2b", "A_newton"):
    vals = [rel_amp(*prof[f"{tag}|beta={b}"]) for b in ("0.0", "0.8", "1.5")]
    if tag != "A_newton":
        allv += vals
    rows.append("%s & %s & %s & %s \\\\" % (names[tag], num(vals[0], 2), num(vals[1], 2), num(vals[2], 2)))
    if tag == "A_simple_2b":
        rows.append("\\midrule")
    if tag == "A_simple_2b":
        direct_vals = vals
tex_table("tab_variants.tex", rows)
put_num("VarMin", min(allv), 1); put_num("VarMax", max(allv), 1)
vn = [rel_amp(*prof[f"A_newton|beta={b}"]) for b in ("0.0", "0.8", "1.5")]; put_num("VarNewtonMin", min(vn), 2); put_num("VarNewtonMax", max(vn), 2)
P["variants_all"] = allv

t = T("aqual_check_log.txt")
g = grab(t, r"Newton:.*<X> = %s, median vtilde = %s, slope b = %s" % (F, F, F)); put_num("AqNewtonX", g[0], 5, True); put_num("AqNewtonV", g[1], 4); put_num("AqNewtonB", g[2], 4, True)
g = grab(t, r"AQUAL :.*<X> = %s, median vtilde = %s, slope b = %s" % (F, F, F)); put_num("AqX", g[0], 4, True); put_num("AqV", g[1], 4); put_num("AqB", g[2], 3, True)
put_num("AqRatio", P["AqV"] / P["AqNewtonV"], 2)
g = grab(t, r"mu_e=%s, L_e=%s, A=%s; potential depth axis/equator = %s" % (F, F, F, F)); put_num("AqMue", g[0], 4); put_num("AqLe", g[1], 4); put_num("AqDepth", g[3], 4)

# self-tests with mock skies
t = T("selftest_geometry_log.txt")
for tag, nm in (("A_newton", "SelfN"), ("A_simple_fq0", "SelfM"), ("B_simple_fq0", "SelfB")):
    blk = t.split(tag + ":")[1]
    g = [float(v) for v in re.findall(r"A = " + F, blk)[:3]]
    put(nm, "%s, %s, %s" % (num(g[0], 2, True), num(g[1], 2, True), num(g[2], 2, True)), g)
t = T("selftest_quad_log.txt")
g = grab(t, r"A_simple_fq0 Q_xx,Q_yy,Q_xy,Q_xz,Q_yz = \[\s*%s\s+%s\s+%s\s+%s\s+%s\s*\]" % (F, F, F, F, F))
put_num("SelfQxx", g[0], 4, True); put_num("SelfQyy", g[1], 4, True)
for tag, nm in (("mond", "FakeM"), ("newton", "FakeN")):
    j = J(f"pilot_fake_{tag}.json")["S1_amp"]; a = [j[k] for k in j]
    put_pm(nm + "x", a[0][0], a[0][1], 2); put_pm(nm + "y", a[1][0], a[1][1], 2); put_pm(nm + "z", a[2][0], a[2][1], 2)
    put_cnt(nm + "N", sum(r["n"] for r in J(f"pilot_fake_{tag}.json")["S1_bins"]))
t = T("selftest_spin_log.txt")
put_num("SelfSpin", grab(t, r"d_z = %s \(expected" % F)[0], 2, True)

# =========================================================================================
# 3  main test
# =========================================================================================
put_cnt("NSone", sum(r["n"] for r in pil["S1_bins"]))
put_cnt("NSoneWide", sum(r["n"] for r in pil["S1_bins"] if r["bin"][0] >= 1.0))
rows = []
for r in pil["S1_bins"]:
    rows.append("%s & %s & %s & %s & %s & %s \\\\" % (binlabel(*r["bin"]), cnt(r["n"]), x1000(*r["X"][0]), x1000(*r["X"][1]), x1000(*r["X"][2]), num(1000 * r["pred"], 1, True)))
tex_table("tab_main_bins.tex", rows)
amp = pil["S1_amp"]; ax = list(amp.keys())
for k, nm in zip(ax, ("Ax", "Ay", "Az")):
    put_pm(nm, amp[k][0], amp[k][1], 3); put_num(nm + "Boot", amp[k][2], 3)
A, sA = amp[ax[0]][0], amp[ax[0]][1]
put_num("AxPlusThree", A + 3 * sA, 2)
put_num("AxSigZero", A / sA, 1); put_num("AxSigOne", (1 - A) / sA, 1); put_num("AxSigMin", (min(allv) - A) / sA, 1)
put_num("AzSigZero", abs(amp[ax[2]][0]) / amp[ax[2]][1], 1)
q = pil["S1_quad"]
for i, nm in enumerate(("Qxx", "Qyy", "Qxy", "Qxz", "Qyz")):
    put_pm("W" + nm, q["q"][i], q["sig"][i], 4)
put_num("WChi", q["chi2"], 1)
t = T("explore_after_log.txt")
g = grab(t, r"Q_xx - Q_yy = %s ± %s\s+\(QUMOND: \+0\.060 -> %s sigma away\);\s+Q_zz = %s ± %s \(%s sigma\)" % (F, F, F, F, F, F))
put_pm("WDxy", g[0], g[1], 4); put_num("WDxySig", g[2], 1); put_pm("WQzz", g[3], g[4], 4); put_num("WQzzSig", abs(g[5]), 1)
put_num("WDxySigMin", (0.060 * min(allv) - g[0]) / g[1], 1)
# controls
t = T("pilot_dr3_log.txt")
put_cnt("NCtwo", grab(t, r"C2 close pairs .*?: N=(\d+)")[0]); put_cnt("NCtwob", grab(t, r"C2b close pairs without angular cut: N=(\d+)")[0])
put_cnt("NCthree", grab(t, r"N_eff=(\d+)")[0]); put_cnt("NCone", grab(t, r"C1 chance pairs .*?: N=(\d+)")[0])
for key, nm in (("C2", "Ctwo"), ("C2b", "Ctwob"), ("C3", "Cthree")):
    for i, a_ in enumerate("xyz"):
        put(nm + a_, x1000(*pil[key][i]), pil[key][i])
put_num("CtwoMaxSig", max(abs(v[0]) / v[1] for v in pil["C2"]), 1)
put_num("CthreeMaxSig", max(abs(v[0]) / v[1] for v in pil["C3"]), 1)
c1 = pil["C1"]; k1 = list(c1.keys())
for k, a_ in zip(k1, "xyz"):
    put_pm("Cone" + a_, c1[k][0], c1[k][1], 2)
c4 = pil["C4"]
put_num("CfourStd", c4["std"], 2); put_num("CfourMin", c4["min"], 2, True); put_num("CfourMax", c4["max"], 2, True); put_num("CfourFrac", 100 * c4["frac_above_gc"], 0)
put_cnt("CfourN", grab(t, r"C4 axis scan \((\d+) independent")[0])
put_pm("CfourCel", *pil["C4_north celestial pole (equatorial)"], 2); put_pm("CfourEcl", *pil["C4_north ecliptic pole"], 2)
lab5 = {"R<0.01": "$R<0.01$", "d<500 pc": "distance $<500$\\,pc", "d<300 pc": "distance $<300$\\,pc", "d>=500 pc": "distance $\\ge 500$\\,pc",
        "|b|>=30": "$|b|\\ge 30^\\circ$", "|b|<30": "$|b|<30^\\circ$", "b>0": "$b>0$", "b<0": "$b<0$", "l<180": "$l<180^\\circ$", "l>=180": "$l\\ge 180^\\circ$",
        "|ecl. latitude|<30": "ecliptic latitude $|\\beta|<30^\\circ$", "|ecl. latitude|>=30": "ecliptic latitude $|\\beta|\\ge 30^\\circ$",
        "MS+MS only": "main-sequence pairs only", "Sigma18 < median": "low local source density", "total mass < 1.2": "total mass $<1.2\\,M_\\odot$",
        "total mass >= 1.2": "total mass $\\ge 1.2\\,M_\\odot$", "theta >= 20\"": "angular separation $\\ge 20''$", "no angular cut": "no angular cut"}
rows = []; c5 = pil["C5"]; keys5 = list(c5.keys()); half = (len(keys5) + 1) // 2
for i in range(half):
    left = keys5[i]; right = keys5[i + half] if i + half < len(keys5) else None
    s = "%s & %s & %s" % (lab5[left], cnt(c5[left][0]), pm(c5[left][1], c5[left][2], 2))
    s += " & %s & %s & %s \\\\" % (lab5[right], cnt(c5[right][0]), pm(c5[right][1], c5[right][2], 2)) if right else " & & & \\\\"
    rows.append(s)
tex_table("tab_cfive.tex", rows)
put_num("CfiveMin", min(v[1] for v in c5.values()), 2, True); put_num("CfiveMax", max(v[1] for v in c5.values()), 2, True)
put_num("CfiveMinDist", min((min(allv) - v[1]) / v[2] for v in c5.values()), 1)
V = pil["V"]
put_pm("VSlope", V[2]["slope"], V[2]["sig"], 3); put_cnt("VN", V[2]["n"]); put_num("VMed", V[2]["med_vt"], 3)
put_pm("VSlopeClose", V[0]["slope"], V[0]["sig"], 3); put_pm("VSlopeMid", V[1]["slope"], V[1]["sig"], 3)
t = T("injection_test_log.txt")
g = grab(t, r"random angles\s*: A_x = %s ± %s" % (F, F)); put_pm("InjZero", g[0], g[1], 3)
g = grab(t, r"\(A=1\)\s*: A_x = %s ± %s \(scatter\), A_y = %s, A_z = %s" % (F, F, F, F)); put_pm("InjOne", g[0], g[1], 3); put_num("InjOneY", g[2], 2, True); put_num("InjOneZ", g[3], 2, True)
g = grab(t, r"A=0\.5\s*: A_x = %s ± %s" % (F, F)); put_pm("InjHalf", g[0], g[1], 3)
t = T("explore_kin_log.txt")
g = grab(t, r"x>=1\.5, error<0\.5, vtilde<1\.2 \(bound\)\s+N=\s*%s\s+Q_xx-Q_yy = %s ± %s\s+Q_zz = %s ± %s\s+A_x = %s ± %s" % (F, F, F, F, F, F, F))
put_cnt("KinBoundN", g[0]); put_pm("KinBoundQzz", g[3], g[4], 4); put_pm("KinBoundAx", g[5], g[6], 2)
g = grab(t, r"x>=1\.5, error<0\.5, vtilde>=1\.2\s+N=\s*%s\s+Q_xx-Q_yy = %s ± %s\s+Q_zz = %s ± %s\s+A_x = %s ± %s" % (F, F, F, F, F, F, F))
put_cnt("KinFastN", g[0]); put_pm("KinFastAx", g[5], g[6], 2); put_pm("KinFastQzz", g[3], g[4], 4)

# =========================================================================================
# 4  alignment with the plane: discovery, replication, overall picture
# =========================================================================================
Z = J("supplementary.json"); T2 = J("tests2_dr3.json"); RP = J("replication_5kpc.json")
z1 = Z["Z1"]; z2 = Z["Z2"]
def qrow(r, nd=4):
    return cnt(r[0]), pm(r[1], r[2], nd)
put_cnt("NDisc", z1["s10-80"][0]); put_pm("QDisc", z1["s10-80"][1], z1["s10-80"][2], 4); put_num("QDiscSig", abs(z1["s10-80"][1]) / z1["s10-80"][2], 1)
put_pm("DxyDisc", z1["s10-80"][3], z1["s10-80"][4], 4)
put_cnt("NClose", z1["s2-10"][0]); put_pm("QClose", z1["s2-10"][1], z1["s2-10"][2], 4)
put_pm("QDiscWide", z1["s20-80"][1], z1["s20-80"][2], 4); put_cnt("NDiscWide", z1["s20-80"][0])
a_ = z1["axis_10-80"]; put("AxisDisc", "$(l,b)=(%.0f^\\circ,\\,%.0f^\\circ)$" % (a_["l"], a_["b"]), [a_["l"], a_["b"]]); put_num("ChiDisc", a_["chi2"], 1)
put_num("AxisDiscPole", 90 - abs(a_["b"]), 0)
# table: discovery by separation (T3a) next to the replication
t3 = T2["T3"]
rows = []
for key, lab in (("s 2-5 kAU", "2--5"), ("s 5-10 kAU", "5--10"), ("s 10-20 kAU", "10--20"), ("s 20-40 kAU", "20--40"), ("s 40-80 kAU", "40--80"), ("s 80-200 kAU", "80--200")):
    r = t3[key]
    rk = {"10--20": "s10-20", "20--40": "s20-40", "40--80": "s40-80"}.get(lab)
    rep = "%s & %s" % (cnt(RP[rk][0]), pm(RP[rk][1], RP[rk][2], 4)) if rk else "-- & --"
    rows.append("%s & %s & %s & %s \\\\" % (lab, cnt(r[0]), pm(r[1], r[2], 4), rep))
rows.append("\\midrule")
rows.append("\\textbf{10--80} & %s & %s & %s & %s \\\\" % (cnt(z1["s10-80"][0]), pm(z1["s10-80"][1], z1["s10-80"][2], 4), cnt(RP["main"][0]), pm(RP["main"][1], RP["main"][2], 4)))
rows.append("2--10 (control) & %s & %s & -- & -- \\\\" % (cnt(z1["s2-10"][0]), pm(z1["s2-10"][1], z1["s2-10"][2], 4)))
tex_table("tab_sep.tex", rows)
put_pm("QDiscA", t3["s 10-20 kAU"][1], t3["s 10-20 kAU"][2], 4); put_pm("QDiscB", t3["s 20-40 kAU"][1], t3["s 20-40 kAU"][2], 4); put_pm("QDiscC", t3["s 40-80 kAU"][1], t3["s 40-80 kAU"][2], 4)
# replication
put_cnt("NRepl", RP["main"][0]); put_pm("QRepl", RP["main"][1], RP["main"][2], 4); put_num("QReplSig", abs(RP["main"][1]) / RP["main"][2], 1)
put_pm("DxyRepl", RP["main"][3], RP["main"][4], 4)
put_num("ReplDist", abs(RP["main"][1] - z1["s10-80"][1]) / math.hypot(RP["main"][2], z1["s10-80"][2]), 1)
put("ReplP", "\\num{%.0e}" % (0.5 * math.erfc(abs(RP["main"][1]) / RP["main"][2] / math.sqrt(2))), 0.5 * math.erfc(abs(RP["main"][1]) / RP["main"][2] / math.sqrt(2)))
put_cnt("NReplCtrl", RP["control"][0]); put_pm("QReplCtrl", RP["control"][1], RP["control"][2], 4)
put_cnt("NInsideNew", RP["inside1kpc"][0]); put_pm("QInsideNew", RP["inside1kpc"][1], RP["inside1kpc"][2], 4)
for k, nm in (("d1000-1500", "ReplDa"), ("d1500-2500", "ReplDb"), ("d2500-5000", "ReplDc")):
    put_pm("Q" + nm, RP[k][1], RP[k][2], 4); put_cnt("N" + nm, RP[k][0])
put_cnt("OverlapPairs", z2["overlap_pairs"]); put_cnt("OverlapStars", z2["overlap_any_star"])
put_cnt("OverlapPairsAll", z2["overlap_pairs_whole_catalogue"]); put_cnt("OverlapStarsAll", z2["overlap_any_star_whole_catalogue"])
put_cnt("NReplNoOv", z2["replication_no_overlap"][0]); put_pm("QReplNoOv", z2["replication_no_overlap"][1], z2["replication_no_overlap"][2], 4)
a_ = z2["axis_replication"]; put("AxisRepl", "$(l,b)=(%.0f^\\circ,\\,%.0f^\\circ)$" % (a_["l"], a_["b"]), [a_["l"], a_["b"]]); put_num("ChiRepl", a_["chi2"], 1)
put_num("AxisReplPole", 90 - abs(a_["b"]), 0)
put_cnt("NAll", z2["all5kpc"][0]); put_pm("QAll", z2["all5kpc"][1], z2["all5kpc"][2], 4); put_num("QAllSig", abs(z2["all5kpc"][1]) / z2["all5kpc"][2], 1)
put_pm("DxyAll", z2["all5kpc"][3], z2["all5kpc"][4], 4)
a_ = z2["axis_all5kpc"]; put("AxisAll", "$(l,b)=(%.0f^\\circ,\\,%.0f^\\circ)$" % (a_["l"], a_["b"]), [a_["l"], a_["b"]]); put_num("ChiAll", a_["chi2"], 1)
put_num("AxisAllPole", 90 - abs(a_["b"]), 0)
put_cnt("DiscInNew", z2["discovery_in_newcat"])
put_pm("QMean", z2["weighted_mean_disc_repl"][0], z2["weighted_mean_disc_repl"][1], 4); put_num("QMeanSig", abs(z2["weighted_mean_disc_repl"][0]) / z2["weighted_mean_disc_repl"][1], 1)
# spatial interpretation: a = 6 Q_zz
aG = 6 * z2["all5kpc"][1]
put_num("aAll", aG, 3, True); put_num("DensPole", 1 + aG, 2); put_num("DensPlane", 1 - aG / 2, 2)
# illustrative fraction
z7 = Z["Z7"]
for k, nm in (("discovery 10-80 kAU", "FracDisc"), ("replication 10-80 kAU", "FracRepl"), ("full catalogue 10-80 kAU", "FracAll"), ("full catalogue 2-8 kAU (control)", "FracCtrl")):
    r = z7[k]
    put_cnt(nm + "N", r[0]); put_cnt(nm + "Par", r[1]); put_cnt(nm + "Perp", r[2]); put_pm(nm + "Pct", 100 * r[3], 100 * r[4], 2, False)
r = z7["full catalogue 10-80 kAU"]
put_num("FracExpected", 100 * (0.5 - aG / (2 * math.pi) * r[5]), 2); put_num("FracCosq", r[5], 3)
put_num("FracMore", 100 * (r[1] - r[2]) / r[2], 1)
# axes (Z3)
z3 = Z["Z3"]
rows = []
for k, lab in (("discovery 10-80 kAU", "discovery, 10--80\\,kAU"), ("replication 10-80 kAU", "replication, 10--80\\,kAU"), ("full catalogue 10-80 kAU", "5\\,kpc catalogue, 10--80\\,kAU"),
               ("discovery catalogue 2-10 kAU (control)", "control, 2--10\\,kAU")):
    r = z3[k]
    rows.append("%s & %s & %s & %s \\\\" % (lab, pm(*r["Galactic pole"], 4), pm(*r["ecliptic pole"], 4), pm(*r["celestial pole"], 4)))
tex_table("tab_axes.tex", rows)
put("EclPole", "$(l,b)=(%s^\\circ,\\,%s^\\circ)$" % ("%.1f" % z3["ecl_pole_lb"][0], "%.1f" % z3["ecl_pole_lb"][1]), z3["ecl_pole_lb"])
r = z3["full catalogue 10-80 kAU"]; put_pm("XGalAll", *r["Galactic pole"], 4); put_pm("XEclAll", *r["ecliptic pole"], 4); put_pm("XCelAll", *r["celestial pole"], 4)
put_num("XCelReplSig", abs(z3["replication 10-80 kAU"]["celestial pole"][0]) / z3["replication 10-80 kAU"]["celestial pole"][1], 1)
# null test (Z4)
z4 = Z["Z4"]
put_num("NullMean", z4["mean"], 5, True); put_num("NullScatter", z4["std"], 5); put_num("NullFormal", z4["formal"], 5); put_num("NullMin", z4["min"], 4, True); put_num("NullMax", z4["max"], 4, True)
put_num("NullSig", abs(z4["measured_in_std"]), 1); put_cnt("NullN", z4["n"])
# minimum angular separation (Z8)
z8 = Z["Z8"]; rows = []
for k, lab in (("theta>=8", "$\\ge 8''$"), ("theta>=12", "$\\ge 12''$"), ("theta>=20", "$\\ge 20''$"), ("theta>=40", "$\\ge 40''$")):
    rows.append("%s & %s & %s \\\\" % (lab, cnt(z8[k][0]), pm(z8[k][1], z8[k][2], 4)))
tex_table("tab_angle.tex", rows)
# chance pairs (T3c)
rows = []
for k, lab in (("shift x 1.5-2.5", "1.5--2.5"), ("shift x 2.5-8.0", "2.5--8"), ("shift x 8-20", "8--20"), ("shift x 20-40", "20--40")):
    r = t3[k]; rows.append("%s & %s & %s & %s \\\\" % (lab, cnt(r[0]), pm(r[1], r[2], 4), pm(r[3], r[4], 4)))
tex_table("tab_chance.tex", rows)
put_pm("ChanceQ", t3["shift x 2.5-8.0"][1], t3["shift x 2.5-8.0"][2], 4); put_cnt("ChanceN", t3["shift x 2.5-8.0"][0])
# sub-samples of the full catalogue (explore_5kpc_log)
t = T("explore_5kpc_log.txt")
rows = []
def block(pattern, labfun):
    out = []
    for m in re.finditer(pattern, t):
        g = m.groups(); out.append((labfun(g), int(g[-3]), float(g[-2]), float(g[-1])))
    return out
hb = block(r"\|z\|\s+(\d+)-\s*(\d+) pc: N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F), lambda g: "height $|z|$ %s--%s\\,pc" % (g[0], g[1]))
bb = block(r"\|b\|\s+(\d+)-(\d+): N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F), lambda g: "latitude $|b|$ %s--%s$^\\circ$" % (g[0], g[1]))
rb = block(r"R ([\d.e-]+)-([\d.e-]+): N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F), lambda g: "$R$ %s--%s" % (g[0], g[1]))
db = [("distance 1--1.5\\,kpc", RP["d1000-1500"][0], RP["d1000-1500"][1], RP["d1000-1500"][2]), ("distance 1.5--2.5\\,kpc", RP["d1500-2500"][0], RP["d1500-2500"][1], RP["d1500-2500"][2]),
      ("distance 2.5--5\\,kpc", RP["d2500-5000"][0], RP["d2500-5000"][1], RP["d2500-5000"][2])]
assert len(hb) == 5 and len(bb) == 4 and len(rb) == 3
allrows = hb + bb + rb
P["Teilstichproben_5kpc"] = [[a[1], a[2], a[3]] for a in allrows]
left = hb + [("distance below 1\\,kpc", RP["inside1kpc"][0], RP["inside1kpc"][1], RP["inside1kpc"][2])] + db
right = bb + rb
tex_table("tab_sub_a.tex", ["%s & %s & %s \\\\" % (a[0], cnt(a[1]), pm(a[2], a[3], 4)) for a in left])
tex_table("tab_sub_b.tex", ["%s & %s & %s \\\\" % (a[0], cnt(a[1]), pm(a[2], a[3], 4)) for a in right])
allrows = hb + bb + rb + [left[5]] + db
put_num("SubNegative", sum(1 for a in allrows if a[2] < 0), 0); put_num("SubCount", len(allrows), 0)
put_pm("QHigh", hb[3][2], hb[3][3], 4)
# jackknife, proper motion (explore_sys_log)
t = T("explore_sys_log.txt")
g = grab(t, r"Wide pairs x 1\.5-8: Q_zz = %s ± %s \(N=(\d+)\)" % (F, F)); put_pm("QWideX", g[0], g[1], 4); put_cnt("NWideX", g[2])
g = grab(t, r"Q_zz between %s and %s; jackknife error %s \(formal %s\)" % (F, F, F, F)); put_num("JackMin", g[0], 4, True); put_num("JackMax", g[1], 4, True); put_num("JackErr", g[2], 4); put_num("JackFormal", g[3], 4)
quad = re.findall(r"l (\d+)-(\d+)\s*: N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F), t); assert len(quad) == 4
put("Quadrants", ", ".join(pm(float(q_[3]), float(q_[4]), 4) for q_ in quad), [[float(q_[3]), float(q_[4])] for q_ in quad])
g = grab(t, r"parallel to the plane \(\|cos\|<0\.5\)\s*: N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F)); put_pm("QPmPar", g[1], g[2], 4); put_cnt("NPmPar", g[0])
g = grab(t, r"perpendicular to the plane \(\|cos\|>=0\.5\)\s*: N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F)); put_pm("QPmPerp", g[1], g[2], 4); put_cnt("NPmPerp", g[0])
blk = t.split("wide pairs x 1.5-8")[1].split("wide pairs x 2.5-8")[0]
g = grab(blk, r"proper motion \(heliocentric\)\s+N=\s*\d+\s+<cos 2psi> = %s ± %s" % (F, F)); put_pm("CosPm", g[0], g[1], 4)
g = grab(blk, r"local standard of rest\s+N=\s*\d+\s+<cos 2psi> = %s ± %s" % (F, F)); put_pm("CosLsr", g[0], g[1], 4)
g = grab(blk, r"for comparison\)\s+N=\s*\d+\s+<cos 2psi> = %s ± %s" % (F, F)); put_pm("CosNorth", g[0], g[1], 4)
blk = t.split("wide pairs x 2.5-8")[1].split("close pairs")[0]
g = grab(blk, r"local standard of rest\s+N=\s*\d+\s+<cos 2psi> = %s ± %s" % (F, F)); put_pm("CosLsrWide", g[0], g[1], 4); put_num("CosLsrWideSig", g[0] / g[1], 1)
# other catalogue
t = T("crosscheck_ps2023_log.txt")
g = grab(t, r"TEST 10-50 kAU, vtilde<2\.5\s*: N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F)); put_cnt("NPSTest", g[0]); put_pm("QPSTest", g[1], g[2], 4)
g = grab(t, r"no velocity cut\s*: N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F)); put_cnt("NPSNoCut", g[0]); put_pm("QPSNoCut", g[1], g[2], 4)
g = grab(t, r"control 2-8 kAU.*?: N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F)); put_cnt("NPSCtrl", g[0]); put_pm("QPSCtrl", g[1], g[2], 4)
# Regression (Z5)
for key, nm in (("discovery_7-80", "RegE"), ("all5kpc_7-80", "RegG")):
    r = Z["Z5"][key]
    put_cnt(nm + "N", r["n"]); put_pm(nm + "a", *r["a"], 4); put_pm(nm + "b", *r["b"], 4); put_pm(nm + "c", *r["c"], 4)
    put_num(nm + "Corr", r["corr_bc"], 2, True)
    put_num(nm + "SigSep", abs(r["separation_only"][2]), 1); put_num(nm + "SigAcc", abs(r["acceleration"][2]), 1); put_num(nm + "SigEnergy", abs(r["binding_energy"][2]), 1)
put_num("MassCtrl", Z["Z5"]["mass_recipe_check"]["max_abs_dev"] * 100, 1); put_cnt("MassCtrlN", Z["Z5"]["mass_recipe_check"]["n"])
# age (explore_age_log)
t = T("explore_age_log.txt")
g = grab(t, r"trend: dQ_zz/dv_tan = %s ± %s\s+\(x 1e-4 per km/s\)\s+-> %s sigma" % (F, F, F)); put_pm("AgeTrend", g[0], g[1], 2); put_num("AgeTrendSig", abs(g[2]), 1)
g = grab(t, r"young: v_tan<20 and M1>=1\.0\s*: N=\s*(\d+)\s+Q_zz = %s ± %s\s+Q_xx" % (F, F)); put_pm("QYoung", g[1], g[2], 4); put_cnt("NYoung", g[0])
g = grab(t, r"old: v_tan>=45 or M1<0\.7\s*: N=\s*(\d+)\s+Q_zz = %s ± %s\s+Q_xx" % (F, F)); put_pm("QOld", g[1], g[2], 4); put_cnt("NOld", g[0])
put_num("YoungOldSig", abs(P["QYoung"][0] - P["QOld"][0]) / math.hypot(P["QYoung"][1], P["QOld"][1]), 1)
g = grab(t, r"M1 0\.0-0\.6: N=\s*(\d+)\s+Q_zz = %s ± %s" % (F, F)); put_pm("QLight", g[1], g[2], 4)
# T3 mass
put_pm("QMassLow", t3["x2.5: mass < 1.0"][1], t3["x2.5: mass < 1.0"][2], 4); put_pm("QMassHigh", t3["x2.5: mass > 1.4"][1], t3["x2.5: mass > 1.4"][2], 4)
put_num("MassSig", abs(t3["x2.5: mass < 1.0"][1] - t3["x2.5: mass > 1.4"][1]) / math.hypot(t3["x2.5: mass < 1.0"][2], t3["x2.5: mass > 1.4"][2]), 1)

# =========================================================================================
# 5  models: tides, stellar fly-bys, molecular clouds, start in the plane
# =========================================================================================
qb = {tuple(r["bin"]): r for r in J("explore_quad_bins.json")}
def enc(fname):
    t = T(fname); blk = t.split("-- selection: bound (E<0)")[1].split("-- selection")[0]; out = {}
    for m in re.finditer(r"x %s-%s: Q_zz = %s ± %s\s+Q_xx-Q_yy = %s ± %s\s+spin d_z = %s ± %s\s+gamma slope = %s ± %s\s+\[(\d+) orbits, (\d+) samples\]" % ((F,) * 10), blk):
        g = [float(v) for v in m.groups()]; out[(g[0], g[1])] = g[2:]
    g = grab(t, r"binaries (\d+); bound at the end (\d+), collision (\d+), escaped (\d+)")
    return out, g
eM, sM = enc("enc_main_result.txt"); eMb, sMb = enc("enc_main_b_result.txt"); eMab, sMab = enc("enc_main_ab_result.txt")
eD, sD = enc("enc_dens3_result.txt"); eT, sT = enc("enc_tide_big_result.txt")
eG, sG = enc("enc_G_main_result.txt"); eGb, sGb = enc("enc_G_main_b_result.txt"); eGab, sGab = enc("enc_G_main_ab_result.txt"); eU, sU = enc("enc_G_up_result.txt")
BINS = ((1.5, 2.5), (2.5, 4.0), (4.0, 8.0), (2.5, 8.0)); WIDE = (2.5, 8.0)
def dist(mod, b):
    """model minus measurement in combined standard deviations"""
    mq = qb[b]["qzz"]
    return (mod[b][0] - mq[0]) / math.hypot(mod[b][1], mq[1])
MODELS = (("tide", eT, "tide"), ("tide, fly-bys (pre-specified run)", eM, "standard"), ("tide, fly-bys (second run)", eMb, "standard_b"),
          ("tide, fly-bys (both runs)", eMab, "standard_ab"), ("tide, fly-bys, threefold density", eD, "threefold"),
          ("tide, fly-bys, clouds (first run)", eG, "clouds"), ("tide, fly-bys, clouds (second run)", eGb, "clouds_b"),
          ("tide, fly-bys, clouds (both runs)", eGab, "clouds_ab"), ("tide, fly-bys, massive clouds", eU, "clouds_massive"))
rows = ["measurement (sample S1) & " + " & ".join(pm(*qb[b]["qzz"], 4) for b in BINS) + " & -- \\\\", "\\midrule"]
P["model_comparison"] = {"measurement": {str(b): qb[b]["qzz"] for b in BINS}}
for lab, mod, key in MODELS:
    P["model_comparison"][key] = {str(b): dict(qzz=mod[b][:2], distance=dist(mod, b)) for b in BINS}
    if key in ("standard_b", "clouds", "clouds_b"):
        continue                                    # single runs of the pairs are given in the text; the table shows the combination
    rows.append("%s & %s & %s \\\\" % (lab, " & ".join(pm(mod[b][0], mod[b][1], 4) for b in BINS), num(dist(mod, WIDE), 1, True)))
    if key == "threefold":
        rows.append("\\midrule")
tex_table("tab_model.tex", rows)
put_pm("QMeasWide", *qb[WIDE]["qzz"], 4); put_cnt("NMeasWide", qb[WIDE]["n"]); put_num("QMeasWideSig", abs(qb[WIDE]["qzz"][0]) / qb[WIDE]["qzz"][1], 1)
put_pm("QModStd", *eM[WIDE][:2], 4); put_pm("QModStdB", *eMb[WIDE][:2], 4); put_pm("QModStdAB", *eMab[WIDE][:2], 4)
put_pm("QModThree", *eD[WIDE][:2], 4); put_pm("QModTide", *eT[WIDE][:2], 4)
put_num("ModDistA", abs(dist(eM, (2.5, 4.0))), 1); put_num("ModDistB", abs(dist(eM, (4.0, 8.0))), 1); put_num("ModDistAll", abs(dist(eM, WIDE)), 1)
put_num("ModDistABA", abs(dist(eMab, (2.5, 4.0))), 1); put_num("ModDistABB", abs(dist(eMab, (4.0, 8.0))), 1); put_num("ModDistABAll", abs(dist(eMab, WIDE)), 1)
put_num("ModThreeDist", abs(dist(eD, WIDE)), 1); put_num("ModTideDist", abs(dist(eT, WIDE)), 1)
put_num("ModRatio", qb[WIDE]["qzz"][0] / eMab[WIDE][0], 1)
put_num("ModFraction", 100 * eMab[WIDE][0] / qb[WIDE]["qzz"][0], 0)
put_pm("ModStdDxy", *eM[WIDE][2:4], 4); put_pm("ModStdDz", *eM[WIDE][4:6], 3); put_pm("ModStdGamma", *eM[WIDE][6:8], 4)
put_pm("ModTideDz", *eT[WIDE][4:6], 3)
# smaller, earlier tidal run (T_newton), analysed in the same way as the other models
eK, sK = enc("enc_tide_small_result.txt")
put_pm("QModTideSmall", *eK[WIDE][:2], 4); put_pm("QModTideSmallMid", *eK[(1.5, 2.5)][:2], 4); put_cnt("NTideSmallPairs", sK[0])
put_num("TideSmallMidSig", abs(eK[(1.5, 2.5)][0] - eT[(1.5, 2.5)][0]) / math.hypot(eK[(1.5, 2.5)][1], eT[(1.5, 2.5)][1]), 1)
put_num("TideSmallZeroSig", abs(eK[(1.5, 2.5)][0]) / eK[(1.5, 2.5)][1], 1)
P["tide_small"] = {str(k): v[:2] for k, v in eK.items()}
for nm, s in (("Std", sM), ("StdAB", sMab), ("Three", sD), ("Tide", sT), ("Cloud", sGab), ("CloudUp", sU)):
    put_cnt("N" + nm + "Pairs", s[0]); put_num("Frac" + nm + "Bound", 100 * s[1] / s[0], 0); put_num("Frac" + nm + "Esc", 100 * s[3] / s[0], 0)
def runline(text, tag):
    m = re.search(r"^%s: .*$" % re.escape(tag), text, re.M)
    assert m, "run not found in log: " + tag
    return m.group(0)
t = T("log_E.txt")
l = runline(t, "E_main"); put_cnt("KicksStd", grab(l, r"fly-bys per binary \(median\) (\d+)")[0]); put_num("VrelMean", grab(l, r"mean relative velocity " + F)[0], 1)
l = runline(t, "E_dens3"); put_cnt("KicksThree", grab(l, r"fly-bys per binary \(median\) (\d+)")[0])
# fly-bys separately for the fate of the binaries (flyby_statistics.txt)
t = T("flyby_statistics.txt")
for nm, tag in (("Std", "E_main"), ("Three", "E_dens3")):
    blk = t.split("== " + tag + ":")[1].split("==")[0]
    g = grab(blk, r"all " + F + r"; remained bound " + F)
    assert int(g[0]) == P["Kicks" + nm], (tag, g[0], P["Kicks" + nm])          # agrees with the log of the run
    put_cnt("Kicks" + nm + "Bound", int(g[1] + 0.5))
    put_num("SepBound" + nm, grab(blk, r"sampling times " + F + r" r_M")[0], 1)
    put_num("BmaxSq" + nm, grab(blk, r"mean b_max\^2 " + F)[0], 2)
t = T("analyse_tide_log.txt").split("== T_newton_big")[1]
g = grab(t, r"8\.0-20\.0\s+\d+\s+%s\s+%s" % (F, F)); put_num("TideWideQ", g[1], 3, True)
# molecular clouds
t = T("log_G.txt")
l = runline(t, "G_main")
put_cnt("CloudZmed", grab(l, r"median vertical amplitude (\d+) pc")[0]); put_cnt("CloudPassages", grab(l, r"cloud passages per binary \(median\) (\d+)")[0])
put_num("CloudDmin", grab(l, r"median closest approach " + F + " pc")[0], 1)
l = runline(t, "G_up")
put_cnt("CloudUpPassages", grab(l, r"cloud passages per binary \(median\) (\d+)")[0]); put_num("CloudUpDmin", grab(l, r"median closest approach " + F + " pc")[0], 1)
put_pm("QModCloud", *eGab[WIDE][:2], 4); put_pm("QModCloudA", *eG[WIDE][:2], 4); put_pm("QModCloudB", *eGb[WIDE][:2], 4); put_pm("QModCloudUp", *eU[WIDE][:2], 4)
put_pm("ModCloudDxy", *eGab[WIDE][2:4], 4); put_pm("ModCloudDz", *eGab[WIDE][4:6], 3)
put_num("ModCloudDistA", abs(dist(eGab, (2.5, 4.0))), 1); put_num("ModCloudDistB", abs(dist(eGab, (4.0, 8.0))), 1); put_num("ModCloudDistAll", abs(dist(eGab, WIDE)), 1)
put_num("ModCloudUpDistAll", abs(dist(eU, WIDE)), 1)
dcl = eGab[WIDE][0] - eMab[WIDE][0]; ecl = math.hypot(eGab[WIDE][1], eMab[WIDE][1])
put_pm("CloudExcess", dcl, ecl, 4); put_num("CloudExcessSig", abs(dcl) / ecl, 1)
put_num("ModCloudFraction", 100 * eGab[WIDE][0] / qb[WIDE]["qzz"][0], 0); put_num("ModCloudUpFraction", 100 * eU[WIDE][0] / qb[WIDE]["qzz"][0], 0)
put_pm("QModCloudMid", *eGab[(1.5, 2.5)][:2], 4); put_pm("QMeasMid", *qb[(1.5, 2.5)]["qzz"], 4); put_pm("QModStdMid", *eMab[(1.5, 2.5)][:2], 4)
# start in the plane
t = T("analyse_fossil_log.txt"); rows = []
for m in re.finditer(r"(\d\.\d)-(\d\.\d)\s+%s \(n=\s*(\d+)\)\s+%s \(n=\s*(\d+)\)\s+%s \(n=\s*(\d+)\)" % (F, F, F), t):
    g = m.groups()
    rows.append("%s--%s & %s & %s & %s \\\\" % (g[0], g[1], num(float(g[2]), 2, True), num(float(g[4]), 2, True), num(float(g[6]), 2, True)))
    last = [float(g[2]), float(g[4]), float(g[6])]
    if g[0] == "0.0":
        first = [float(g[2]), float(g[4]), float(g[6])]
assert len(rows) == 6
tex_table("tab_fossil.tex", rows)
put("FossilStart", "%s, %s and %s" % tuple(num(v, 2, True) for v in first), first); put("FossilEnd", "%s, %s and %s" % tuple(num(v, 2, True) for v in last), last)
put_num("FossilFrac", 100 * abs(z2["all5kpc"][1]) / abs(np.mean(last)), 0)
left = [100 * l_ / f_ for l_, f_ in zip(last, first)]
put_num("FossilLeftMin", min(left), 0); put_num("FossilLeftMax", max(left), 0); P["fossil_left_all"] = left
g = grab(runline(T("log_F.txt"), "F_fossil"), r"status ok/collision/escaped: \[(\d+), (\d+), (\d+)\]"); put_cnt("NFossil", sum(g)); put_num("FracFossilBound", 100 * g[0] / sum(g), 0)

# =========================================================================================
# 6  sense of rotation and orbital planes
# =========================================================================================
t1 = T2["T1"]
rows = []
for r, lab in zip(t1, ("0.1--0.6", "0.6--1.5", "1.5--8")):
    rows.append("%s & %s & %s & %s & %s \\\\" % (lab, cnt(r["n"]), pm(r["d"][0][0], r["d"][0][1], 3), pm(r["d"][1][0], r["d"][1][1], 3), pm(r["d"][2][0], r["d"][2][1], 3)))
tex_table("tab_spin.tex", rows)
put_pm("DzClose", *t1[0]["d"][2], 3); put_num("DzCloseSig", abs(t1[0]["d"][2][0]) / t1[0]["d"][2][1], 1); put_pm("DzWide", *t1[2]["d"][2], 3)
put_num("DzMaxSig", max(abs(r["d"][k][0]) / r["d"][k][1] for r in t1 for k in range(3)), 1)
t2 = T2["T2"]
rows = []
for r in t2:
    rows.append("%s & $\\ge %d$ & %s & %s & %s \\\\" % (binlabel(*r["bin"]).replace(".0", ""), r["cut"], cnt(r["n"]), pm(r["slope"], r["err"], 4), num(r["mean"], 3)))
tex_table("tab_planes.tex", rows)
r = [q_ for q_ in t2 if q_["bin"][0] == 1.5 and q_["cut"] == 3][0]; put_pm("GammaWide", r["slope"], r["err"], 4); put_cnt("GammaWideN", r["n"]); put_num("GammaWideSig", abs(r["slope"]) / r["err"], 1)
z6 = Z["Z6"]; rows = []
for r in z6:
    lab = ("%g--%g" % (r["theta"][0], r["theta"][1])) if r["theta"][1] else ("$\\ge$ %g" % r["theta"][0])
    rows.append("%s & %s & %s & %s & %s & %s \\\\" % (lab, cnt(r["n"]), pm(*r["d_ecl"], 3), pm(*r["d_gal"], 3), num(r["chi2"], 1), ("%.0f$^\\circ$" % min(r["sep_from_ecl_pole_deg"], 180 - r["sep_from_ecl_pole_deg"])) if r["chi2"] > 16.3 else "--"))
tex_table("tab_artefact.tex", rows)
put_pm("ArtEcl", *z6[0]["d_ecl"], 3); put_num("ArtChi", z6[0]["chi2"], 0); put_num("ArtAngle", min(z6[0]["sep_from_ecl_pole_deg"], 180 - z6[0]["sep_from_ecl_pole_deg"]), 0)

# =========================================================================================
# 7  independent selection from the Gaia DR3 source table
# =========================================================================================
im = J("ind_meta.json"); put_cnt("IndNDownload", im["n_downloaded"]); put_cnt("IndNStars", im["n"])
t = T("ind_filter_log.txt")
g = grab(t, r"real candidates (\d+); after environment filter (\d+); after multiplicity filter (\d+)"); put_cnt("IndNCand", g[0]); put_cnt("IndNCandEnv", g[1]); put_cnt("IndNCandMult", g[2])
g = grab(t, r"cross pairs (\d+); after environment filter (\d+); after multiplicity filter (\d+)"); put_cnt("IndNCross", g[0]); put_cnt("IndNCrossMult", g[2])
assert int(grab(T("ind_search_log.txt"), r"real search: (\d+) candidate pairs")[0]) == P["IndNCand"]
t = T("ind_brute_log.txt"); assert "BRUTE-FORCE VALIDATION: PASSED" in t
bres = re.findall(r"real pairs: direct\s+(\d+), grid\s+(\d+), identical: (\w+)\s+cross pairs: direct\s+(\d+), grid\s+(\d+), identical: (\w+)", t)
assert len(bres) == 6 and all(b[2] == "True" and b[5] == "True" for b in bres)
put_cnt("IndBruteReal", sum(int(b[0]) for b in bres)); put_cnt("IndBruteCross", sum(int(b[3]) for b in bres)); put_cnt("IndBrutePatches", len(bres))
ij = J("ind_injection_result.json"); assert ij["passed"] and ij["complete"] and ij["n_found"] == ij["n_direct_ok"]
put_cnt("IndInjN", ij["n_injected"]); put_cnt("IndInjOK", ij["n_direct_ok"])
r = ij["+ retained classes, 10-80 kAU"]; put_pm("IndInjQ", *r["qzz"], 4); put_pm("IndInjDxy", *r["dxy"], 4); put_cnt("IndInjNWide", r["n"])
put_num("IndInjFactor", abs(J("ind_result.json")["primary"]["qzz_corr"][0]) / r["qzz"][1], 0)
ir = J("ind_result.json"); pr = ir["primary"]; assert ir["decision"]["verdict"] == "confirmed"
put_pm("IndQ", *pr["qzz_corr"], 4); put_cnt("IndNMain", pr["n"]); put_num("IndFMain", pr["f_chance"], 3); put_num("IndQSig", ir["decision"]["significance"], 1)
put_num("IndDist", ir["decision"]["distance_from_reference_sigma"], 2); put_pm("IndDxy", *pr["dxy_corr"], 4); put_pm("IndQObs", *pr["qzz_obs"], 4)
put_pm("IndRef", *ir["decision"]["reference"], 4)
c = ir["control"]; put_pm("IndQCtrl", *c["qzz_corr"], 4); put_cnt("IndNCtrl", c["n"])
cr = [x for x in ir["cross"] if x["range_kAU"] == [10.0, 80.0]][0]; put_pm("IndCrossQ", *cr["qzz"], 4); put_cnt("IndNCrossRet", cr["n"])
put_pm("IndCrossQAll", *ir["cross_all_classes"]["qzz"], 4); put_cnt("IndNCrossAll", ir["cross_all_classes"]["n"])
ov = ir["overlap"]; assert ov["n_new"] == pr["n"]
put_cnt("IndNLowPurity", ov["n_in_catalogue_any_R"] - ov["n_common"]); put_cnt("IndNUnlisted", ov["n_new"] - ov["n_in_catalogue_any_R"])
put_cnt("IndNCommon", ov["n_common"]); put_cnt("IndNCatRecovered", ov["n_catalogue_recovered"]); put_cnt("IndNCatSample", ov["n_catalogue_sample"]); put_cnt("IndNAnyR", ov["n_in_catalogue_any_R"])
put_pm("IndQCommon", *ir["common"]["qzz_obs"], 4); put_cnt("IndNNewOnly", ir["new_only"]["n"]); put_pm("IndQNewOnly", *ir["new_only"]["qzz_obs"], 4)
put_num("IndQNewOnlySig", abs(ir["new_only"]["qzz_obs"][0]) / ir["new_only"]["qzz_obs"][1], 1)
assert ir["new_only"]["n"] + ov["n_common"] == pr["n"]
bins = {tuple(b["range_kAU"]): b for b in ir["bins"]}
def indrow(b, lab, bold=False):
    f = (lambda s_: "\\textbf{%s}" % s_) if bold else (lambda s_: s_)
    return "%s & %s & %s & %s & %s \\\\" % (f(lab), f(cnt(b["n"])), f(num(b["f_chance"], 3)), f(pm(*b["qzz_corr"], 4)), f(pm(*b["dxy_corr"], 4)))
rows = [indrow(bins[(2.0, 5.0)], "2--5"), indrow(bins[(5.0, 10.0)], "5--10"), indrow(bins[(10.0, 20.0)], "10--20"), indrow(bins[(20.0, 40.0)], "20--40"),
        indrow(bins[(40.0, 80.0)], "40--80"), "\\midrule", indrow(c, "2--10 (control)"), indrow(pr, "10--80", True)]
tex_table("tab_ind_bins.tex", rows)
P["ind_bins"] = {str(k): [v["n"], v["f_chance"], v["qzz_corr"]] for k, v in bins.items()}
slab = {"sig_dv < 0.2 km/s": "$\\sigma_{\\Delta v}<0.2$\\,km\\,s$^{-1}$", "sig_dv >= 0.2 km/s": "$\\sigma_{\\Delta v}\\ge0.2$\\,km\\,s$^{-1}$", "d < 400 pc": "distance $<400$\\,pc",
        "d >= 400 pc": "distance $\\ge400$\\,pc", "|b| < 30 deg": "$|b|<30^\\circ$", "|b| >= 30 deg": "$|b|\\ge30^\\circ$", "b > 0": "$b>0$", "b < 0": "$b<0$"}
sp = ir["splits"]; assert len(sp) == 8; rows = []
for i in range(4):
    a, b = sp[2 * i], sp[2 * i + 1]
    rows.append("%s & %s & %s & %s & %s & %s \\\\" % (slab[a["label"]], cnt(a["n"]), pm(*a["qzz_obs"], 4), slab[b["label"]], cnt(b["n"]), pm(*b["qzz_obs"], 4)))
tex_table("tab_ind_splits.tex", rows)
put_cnt("IndSplitNegative", sum(1 for s_ in sp if s_["qzz_obs"][0] < 0)); put_cnt("IndSplitN", len(sp))
cl = J("ind_classes.json"); rows = []
S_ED = [2, 5, 10, 20, 40, 80]; B_ED = [(0, 15), (15, 30), (30, 90)]
for i in range(5):
    for j, (b0, b1) in enumerate(B_ED):
        cells = []
        for k in sorted((c_ for c_ in cl if c_["s"] == [1000.0 * S_ED[i], 1000.0 * S_ED[i + 1]] and c_["babs"] == [float(b0), float(b1)]), key=lambda c_: c_["sig"][0]):
            txt = "%s (%s)" % (cnt(k["n_cand"]), num(k["n_cross_half"] / k["n_cand"], 2))
            cells.append(txt if k["retained"] else "\\textit{%s}" % txt)
        assert len(cells) == 5
        rows.append("%s & %s & %s \\\\" % (("%d--%d" % (S_ED[i], S_ED[i + 1])) if j == 0 else "", ("$<15^\\circ$", "$15$--$30^\\circ$", "$\\ge30^\\circ$")[j], " & ".join(cells)))
    if i < 4:
        rows.append("\\addlinespace")
tex_table("tab_ind_classes.tex", rows)
put_cnt("IndClassN", len(cl)); put_cnt("IndClassKept", sum(1 for c_ in cl if c_["retained"]))

# =========================================================================================
# 7b  null test with unrelated pairs of stars (optical pairs)
# =========================================================================================
oc = J("optical_check.json"); assert oc["passed"] and "CHECK: PASSED" in T("optical_check_log.txt")
put_cnt("OptCheckPrim", oc["n_primaries"]); put_cnt("OptCheckPairs", oc["n_pairs"])
osy = J("optical_synthetic.json"); assert osy["passed"] and osy["uniform"]["passed"] and osy["injection"]["passed"]
put_cnt("OptSynStars", osy["n_stars"]); put_cnt("OptSynPairs", osy["uniform"]["n_pairs"]); put_pm("OptSynQ", *osy["uniform"]["qzz"], 5); put_num("OptSynChi", osy["uniform"]["chi2"], 1)
oi = osy["injection"]; put_cnt("OptInjN", osy["n_injected"]); put_cnt("OptInjPairs", oi["n_injected_pairs"]); put_num("OptInjTrue", osy["q_injected"], 2, True)
put_num("OptInjExp", oi["qzz_expected"], 5, True); put_pm("OptInjMeas", *oi["qzz"], 5); put_num("OptInjChi", oi["chi2"], 1)
orr = J("optical_result.json")
def oq(r, key="qzz"):
    return r[key][0], r[key][3]                      # value and the larger of the formal and the jackknife error
put_cnt("OptNAll", orr["n_T2"]); put_cnt("OptNEight", orr["n_T2_8"])
op = orr["T2_main"]; od = orr["decision"]
assert od["outcome"] == "A" and not op["g1_bins_merged"] and op["represented"] > 0.99
put_pm("OptQ", *oq(op), 5); put_cnt("OptN", op["n"]); put("OptNeff", "\\num{%se%d}" % (("%.1e" % op["n_eff"]).split("e")[0], int(("%.1e" % op["n_eff"]).split("e")[1])), op["n_eff"]); put_num("OptRepresented", op["represented"], 3)
put_num("OptBound", od["bound"], 5); put_num("OptBoundPct", 100 * od["fraction_of_signal"], 1); put_num("OptLimit", orr["reference"]["limit"], 4)
put_cnt("OptNBin", op["n_binaries"]); put_num("OptBinFrac", 100.0 * op["n_binaries"] / P["IndNMain"], 1)
put_num("OptJack", op["qzz"][2], 5); put_num("OptFormal", op["qzz"][1], 5)
o1 = orr["T1_main"]
put_pm("OptTone", *oq(o1), 4); put_cnt("OptNTone", o1["n"]); put_cnt("OptNToneAll", o1["n_all"])
put_num("OptToneZero", abs(o1["from_zero_sigma"]), 1); put_num("OptToneRef", o1["from_reference_sigma"], 1)
put_num("OptToneRefComb", (o1["qzz"][0] - orr["reference"]["qzz_binaries"]) / math.hypot(o1["qzz"][3], orr["reference"]["sigma"]), 1)
put_num("OptToneBoundPct", 100 * (abs(o1["qzz"][0]) + 2 * o1["qzz"][3]) / abs(orr["reference"]["qzz_binaries"]), 0)
put_pm("OptToneUnw", *oq(orr["T1_main_unweighted"]), 5); put_pm("OptToneCtrl", *oq(orr["T1_ctrl"]), 4); put_cnt("OptNToneCtrl", orr["T1_ctrl"]["n_all"])
put_pm("OptQCtrl", *oq(orr["T2_ctrl"]), 5); put_pm("OptQUnw", *oq(orr["T2_unweighted"]), 5)
put_pm("OptDxy", *oq(op, "dxy"), 5); put_pm("OptDxyCtrl", *oq(orr["T2_ctrl"], "dxy"), 4); put_pm("OptEcl", *oq(op, "qecl"), 5); put_num("OptEclSig", abs(op["qecl"][0]) / op["qecl"][3], 1)
obins = orr["by_theta"] + orr["by_b"] + orr["by_G2"] + orr["by_G1"] + orr["by_hemisphere"]
put_cnt("OptBinCount", len(obins)); put_num("OptBinMaxSig", max(abs(r["qzz"][0]) / r["qzz"][3] for r in obins), 1)
ob = {tuple(r["range"]): r for r in orr["below"]}
for nm_, key in (("A", (2.0, 4.0)), ("B", (4.0, 8.0))):
    r = ob[key]
    put_pm("OptBelow%sQ" % nm_, *oq(r), 4); put_pm("OptBelow%sEcl" % nm_, *oq(r, "qecl"), 4); put_cnt("OptNBelow%s" % nm_, r["n"])
    put_num("OptBelow%sQSig" % nm_, abs(r["qzz"][0]) / r["qzz"][3], 1); put_num("OptBelow%sEclSig" % nm_, abs(r["qecl"][0]) / r["qecl"][3], 1)
rows = []
for r in orr["below"]:
    rows.append("%g--%g & %s & -- & %s & %s \\\\" % (r["range"][0], r["range"][1], cnt(r["n"]), x1000(*oq(r), 2), x1000(*oq(r, "qecl"), 2)))
rows.append("\\midrule")
for r in orr["by_theta_coarse"]:
    rows.append("%g--%g & %s & %s & %s & %s \\\\" % (r["range"][0], r["range"][1], cnt(r["n"]), cnt(r["n_binaries"]), x1000(*oq(r), 2), x1000(*oq(r, "qecl"), 2)))
rows.append("\\midrule")
rows.append("\\textbf{8--240 (T2)} & \\textbf{%s} & \\textbf{%s} & \\textbf{%s} & \\textbf{%s} \\\\" % (cnt(op["n"]), cnt(op["n_binaries"]), x1000(*oq(op), 2), x1000(*oq(op, "qecl"), 2)))
rows.append("8--240 (T1) & %s & %s & %s & %s \\\\" % (cnt(o1["n"]), cnt(o1["n_binaries"]), x1000(*oq(o1), 2), x1000(*oq(o1, "qecl"), 2)))
tex_table("tab_optical.tex", rows)
P["optical_by_theta"] = [[r["range"], r["n"], r["qzz"], r["qecl"]] for r in orr["below"] + orr["by_theta"]]
oe = J("optical_explore.json")
oo = {tuple(r["range"]): r for r in oe["optical"]}
r = oo[(2.0, 8.0)]
put_num("OptAxisEcl", r["largest_to_ecliptic_pole"][0], 0); put_num("OptAxisEclLo", r["largest_to_ecliptic_pole"][1], 0); put_num("OptAxisEclHi", r["largest_to_ecliptic_pole"][2], 0)
put_num("OptAxisGal", r["largest_to_galactic_pole"][0], 0); put_cnt("OptNClose", r["n"]); put_pm("OptCloseEcl", *r["qecl"], 4); put_num("OptCloseEclSig", abs(r["qecl"][0]) / r["qecl"][1], 1)
put_pm("OptEclMid", *oo[(8.0, 15.0)]["qecl"], 5); put_pm("OptEclWide", *oo[(15.0, 240.0)]["qecl"], 5)
rb = oe["binaries"][0]; assert rb["label"] == "10-80 kAU" and rb["n"] == P["IndNMain"]
put_pm("OptBinEcl", *rb["qecl"], 4); put_num("OptBinAxisGal", rb["smallest_to_galactic_pole"][0], 0)
put_num("OptBinAxisGalLo", rb["smallest_to_galactic_pole"][1], 0); put_num("OptBinAxisGalHi", rb["smallest_to_galactic_pole"][2], 0)
pp = oe["patterns"]; assert "Galactic plane" in pp[0]["label"] and "optical pairs" in pp[1]["label"]
put_num("OptPatPlaneChi", pp[0]["chi2"], 1); put_num("OptPatScanChi", pp[1]["chi2"], 1); put_num("OptPatZeroChi", pp[0]["chi2_zero"], 1)
put_pm("OptPatPlaneAmp", *pp[0]["amplitude"], 4)
put("OptRefK", x1000(pr["qzz_corr"][0], pr["qzz_corr"][1], 1), [1000 * v for v in pr["qzz_corr"]])
# exploratory: close optical pairs, scan directions (opt_close.py) and plane alignment by direction (opt_explore.py)
ocl = J("optical_close.json")
sr = ocl["scan_reference"]; put_cnt("OptScanRef", sr["n"]); put_num("OptScanPct", 100.0 * (sr["n"] + sr["without_values"]) / P["IndNDownload"], 0)
put_num("OptScanInnerAxis", sr["inner_galaxy"]["axis_from_galactic_north_deg"], 0)
oc_ = {tuple(r["range"]): r for r in ocl["optical"]}
ob_ = {r["label"]: r for r in ocl["binaries"]}
def sig(v):
    return abs(v[0]) / v[1]
for nm_, r in (("CloseA", oc_[(2.0, 4.0)]), ("CloseB", oc_[(4.0, 8.0)]), ("CloseC", oc_[(8.0, 15.0)]), ("CloseBin", ob_["binaries, 10-80 kAU"]), ("CloseCtl", ob_["binaries, 2-10 kAU"])):
    put_pm(nm_ + "Scan", *r["scan_alone"], 3); put_pm(nm_ + "Four", *r["cos4_low_beta"][:2], 3); put_pm(nm_ + "Gal", *r["gal_alone"], 4)
    put_pm(nm_ + "Inner", *r["gal_inner"][:2], 4); put_pm(nm_ + "Else", *r["gal_elsewhere"][:2], 4)
    dg = {x[0]: x[1:] for x in r["gal_by_dG"]}
    put_pm(nm_ + "DGSmall", *dg["<1"][:2], 4); put_pm(nm_ + "DGLarge", *dg[">=3"][:2], 4)
    put_pm(nm_ + "GalJoint", *r["scan_joint"]["q_gal"], 4)
put_num("CloseAScanSig", sig(oc_[(2.0, 4.0)]["scan_alone"]), 1); put_num("CloseAFourSig", sig(oc_[(2.0, 4.0)]["cos4_low_beta"]), 1)
put_cnt("CloseAFourN", oc_[(2.0, 4.0)]["cos4_low_beta"][2])
hg = oc_[(2.0, 4.0)]["hist_gal_inner"]; ng = sum(hg)
put_cnt("CloseAInnerN", ng); put_num("ClosePeakPlane", 100.0 * (hg[6] * 12.0 / ng - 1.0), 0); put_num("ClosePeakOther", 100.0 * (hg[1] * 12.0 / ng - 1.0), 0)
put_num("ClosePeakErr", 100.0 * math.sqrt(12.0 / ng), 0)
assert max(range(12), key=lambda i: hg[i]) == 6
for nm_, lab in (("CloseBinFifteen", "binaries, 10-80 kAU, theta >= 15\""), ("CloseBinThirty", "binaries, 10-80 kAU, theta >= 30\"")):
    r = ob_[lab]; put_pm(nm_ + "Gal", *r["gal_alone"], 4); put_cnt(nm_ + "N", r["n"]); put_num(nm_ + "Sig", sig(r["gal_alone"]), 1)
def crow(lab, r):
    dg = {x[0]: x[1:] for x in r["gal_by_dG"]}
    return "%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (lab, cnt(r["n"]), x1000(*r["scan_alone"], 1), x1000(*r["cos4_low_beta"][:2], 1), x1000(*r["gal_alone"], 1),
            x1000(*r["gal_inner"][:2], 1), x1000(*r["gal_elsewhere"][:2], 1), x1000(*dg["<1"][:2], 1), x1000(*dg[">=3"][:2], 1))
rows = [crow("optical, $2''$--$4''$", oc_[(2.0, 4.0)]), crow("optical, $4''$--$8''$", oc_[(4.0, 8.0)]), crow("optical, $8''$--$15''$", oc_[(8.0, 15.0)]), "\\midrule",
        crow("binaries, 10--80\\,kAU", ob_["binaries, 10-80 kAU"]), crow("binaries, 2--10\\,kAU", ob_["binaries, 2-10 kAU"])]
tex_table("tab_optical_close.tex", rows)
pd_ = {tuple(r["range"]): r for r in oe["plane_by_direction"]}
for nm_, key in (("PlaneInnerA", (8.0, 11.0)), ("PlaneInnerB", (11.0, 15.0)), ("PlaneInnerC", (15.0, 21.0)), ("PlaneInnerD", (30.0, 240.0))):
    put_pm(nm_, *pd_[key]["inner"][:2], 4 if key[0] < 30 else 5)
put_pm("PlaneElseB", *pd_[(4.0, 8.0)]["elsewhere"][:2], 4); put_pm("PlaneElseC", *pd_[(8.0, 11.0)]["elsewhere"][:2], 4)
put_cnt("OptNBinClose", int(orr["by_theta_coarse"][0]["n_binaries"])); put_num("OptBinClosePct", 100.0 * orr["by_theta_coarse"][0]["n_binaries"] / P["IndNMain"], 1)
assert orr["by_theta_coarse"][0]["range"] == [8.0, 15.0]

# =========================================================================================
# 8  direct two-body solution
# =========================================================================================
tb = J("twobody_simple.json")
def sci(v):
    m, e_ = ("%.0e" % v).split("e")
    return "\\ensuremath{%s\\times10^{%d}}" % (m, int(e_))
put("TwoBodySingleMaxR", sci(tb["single_mass_max_abs_diff_R"]), tb["single_mass_max_abs_diff_R"]); put("TwoBodySingleMaxT", sci(tb["single_mass_max_abs_diff_T"]), tb["single_mass_max_abs_diff_T"])
g = grab(T("twobody_table_simple_log.txt"), r"median %s, max %s" % (F, F)); put("TwoBodyMomMedian", sci(g[0]), g[0]); put("TwoBodyMomMax", sci(g[1]), g[1])
rows = []; eq = [r for r in tb["two_body"] if r["m1"] == 0.5]
for r in eq:
    if r["alpha"] == 90.0:
        rows.append("%s & %d$^\\circ$ & %s & %s & 0 & 0 \\\\" % ("", r["alpha"], num(r["R"] - 1, 3, True), num(r["R_approx"] - 1, 3, True)))
        rows.append("\\addlinespace")
    else:
        rows.append("%s & %d$^\\circ$ & %s & %s & %s & %s \\\\" % (("%g" % r["d"]) if r["alpha"] == 30.0 else "", r["alpha"], num(r["R"] - 1, 3, True), num(r["R_approx"] - 1, 3, True),
                                                             num(r["T"], 3, True), num(r["T_approx"], 3, True)))
tex_table("tab_twobody.tex", rows[:-1])
P["twobody_equal"] = eq
uneq = [r for r in tb["two_body"] if r["m1"] != 0.5]; put_cnt("TwoBodyUnequalN", len(uneq))
# symmetric part of the 2:1 solution against the equal-mass solution, at the same separation and angle
dR = []; dT = []
for r in eq:
    for u_ in uneq:
        if u_["d"] == r["d"] and u_["alpha"] == r["alpha"]:
            v_ = [w for w in uneq if w["d"] == r["d"] and w["alpha"] == 180.0 - r["alpha"]]
            if v_:
                dR.append(abs(0.5 * (u_["R"] + v_[0]["R"]) - r["R"]) / r["R"])
                if r["alpha"] != 90.0:
                    dT.append(abs(0.5 * (u_["T"] - v_[0]["T"]) - r["T"]) / abs(r["T"]))
put_num("TwoBodyUnequalR", 100 * max(dR), 1); put_num("TwoBodyUnequalT", 100 * max(dT), 0); P["twobody_unequal_dev"] = dict(R=dR, T=dT)
put_num("VarDirect", direct_vals[2], 2); put_num("VarDirectFlat", direct_vals[0], 2)
tv = J("template_v2.json"); k0 = "x (Galactic centre)"
a0_ = tv["A_simple_2b|beta=0.0"][k0]; a2_ = tv["A_simple_2b|beta=1.5"][k0]
put_pm("AxTwoBody", a0_[0], a0_[1], 3); put_num("AxTwoBodySig", (1 - a0_[0]) / a0_[1], 1)
put_pm("AxTwoBodySteep", a2_[0], a2_[1], 3); put_num("AxTwoBodySteepSig", (1 - a2_[0]) / a2_[1], 1)
put_num("TemplateTwoSig", min((1 - v[k0][0]) / v[k0][1] for v in tv.values()), 1)

# =========================================================================================
# 9  verification
# =========================================================================================
REP = os.path.join(here, "..", "..", "reproduce")
zw = J("independent_reanalysis.json")["comparisons"]
put_cnt("SecondN", len(zw)); put_cnt("SecondOk", sum(1 for k in zw if k["ok"]))
put("SecondMaxQ", sci(max(abs(k["difference"]) for k in zw if "Q_zz" in k["quantity"] and "error" not in k["quantity"])), 0)
put("SecondMaxA", sci(max(abs(k["difference"]) for k in zw if "amplitude" in k["quantity"])), 0)
fp = J("check_formulas.json")
put_cnt("FormulaN", len(fp)); put_cnt("FormulaOk", sum(1 for k in fp if k["ok"]))
pulls = [abs(k["deviation_in_sigma"]) for k in fp if "deviation_in_sigma" in k]
put_cnt("FormulaMC", len(pulls)); put_num("FormulaMaxSig", max(pulls), 1)
sn = J("recompute_sample_orbits.json")
put_cnt("SimRuns", len(sn)); put_cnt("SimOrbits", sum(v["orbits"] for v in sn.values())); put_cnt("SimSame", sum(v["identical_within_storage_precision"] for v in sn.values()))
put("SimMaxDev", sci(max(v["max_dev"] for v in sn.values())), max(v["max_dev"] for v in sn.values()))
rr = J("rerun_comparison.json")
put_cnt("RerunN", len(rr["runs"])); put_cnt("RerunIdentical", sum(1 for v in rr["runs"].values() if v["identical"])); put_cnt("RerunOrbits", sum(v["orbits"] for v in rr["runs"].values()))

# checksums of the plans and table of the simulation runs
PLAN = os.path.join(here, "..", "..", "plans")
ORIGINALS = {"Analyseplan_Orientierungstest_2026-11-22.md": "analysis_plan_orientation_test_2026-11-22.md",
             "Zusatzplan_Drehsinn_Bahnebenen_2026-11-22.md": "supplementary_plan_spin_and_orbital_planes_2026-11-22.md",
             "Replikationsplan_jenseits_1kpc_2026-11-22.md": "replication_plan_beyond_1kpc_2026-11-22.md",
             "Zusatz_Gegenprobe_andere_Suchmethode_2026-11-22.md": "addendum_cross_check_other_search_method_2026-11-22.md"}
rows = []
for line in open(os.path.join(PLAN, "SHA256SUMS_plans.txt"), encoding="utf-8"):
    if line.strip() and not line.startswith("#"):
        h, name = line.split()
        shown = ORIGINALS.get(name, name)
        assert os.path.exists(os.path.join(PLAN, shown)), shown
        rows.append("{\\scriptsize\\texttt{%s}}%s & {\\tiny\\texttt{%s}} \\\\" % (shown.replace("_", "\\_"), "$^\\ast$" if name in ORIGINALS else "", h))
tex_table("tab_sha_plans.tex", rows)
sys.path.insert(0, REP)
from runs import RUNS
rows = []
for tag, p_ in RUNS.items():
    d = np.load(os.path.join(REP, "samples", f"sample_sim_{tag}.npz")); st = d["status_all"]; n = int(d["n_all"])
    assert n == p_["N"]
    k = p_["kind"]
    if k == "A":
        law = {"newton": "Newton", "simple": "simple, $f_q=%g$" % p_["f_q"], "mls": "McGaugh et al., $f_q=%g$" % p_["f_q"], "simple_2b": "simple, direct two-body"}[p_["func"]]
        dur = "40 orbits"; ecc = "%g" % p_["e_alpha"]; alo = "0.05--30"
    elif k == "B":
        law = "simple, $f_q=0$"; dur = "1--2"; ecc = "1"; alo = "0.5--30"
    elif k == "T":
        law = "Newton, tide"; dur = "%g--%g" % (p_["Tb_gyr"], p_["T_gyr"]); ecc = "%g" % p_["e_alpha"]; alo = "%g--30" % p_["a_lo"]
    elif k == "E":
        law = "Newton, tide, fly-bys ($n\\times%g$)" % p_["dens"]; dur = "%g--%g" % (p_["Tb_gyr"], p_["T_gyr"]); ecc = "%g" % p_["e_alpha"]; alo = "1.2--12"
    elif k == "G":
        law = "as E, clouds of $%s\\,\\Msun$" % {3e5: "3\\times10^5", 1e6: "10^6"}[p_["M_c"]]; dur = "%g--%g" % (p_["Tb_gyr"], p_["T_gyr"]); ecc = "%g" % p_["e_alpha"]; alo = "1.2--12"
    else:
        law = "Newton, tide, fly-bys ($n\\times%g$)" % p_["dens"]; dur = "0--5"; ecc = "1.3"; alo = "1.2--8"
    rows.append("\\texttt{%s} & %s & %s & %s & %s & %s & %d & %s / %s / %s \\\\" % (tag.replace("_", "\\_"), law, cnt(n), alo, ecc, dur, p_["seed"], cnt(st[0]), cnt(st[1]), cnt(st[2])))
tex_table("tab_runs.tex", rows)
put_cnt("NRuns", len(RUNS))

# =========================================================================================
with open(os.path.join(here, "numbers.tex"), "w", encoding="utf-8") as f:
    f.write("% generated by make_numbers.py - do not edit by hand\n")
    for k in sorted(M):
        f.write("\\newcommand{\\%s}{%s}\n" % (k, M[k]))
json.dump(P, open(os.path.join(here, "numbers_log.json"), "w"), indent=1, default=float)
print(f"{len(M)} macros and {len([f for f in os.listdir(here) if f.startswith('tab_')])} tables written")
