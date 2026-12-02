"""Compares newly computed field tables (field_simple.npz, field_mls.npz, field_simple_2b.npz) with the samples of the
tables shipped with the package.
Usage: python3 compare_field.py <directory with sample_field_*.npz> <directory with field_*.npz> [name ...]"""
import sys, os, numpy as np
ref_dir, new_dir = sys.argv[1], sys.argv[2]
names = sys.argv[3:] or ["simple", "mls"]
ok_all = True
for func in names:
    r = np.load(os.path.join(ref_dir, f"sample_field_{func}.npz")); n = np.load(os.path.join(new_dir, f"field_{func}.npz"))
    iu, jm = r["iu"], r["jm"]
    same_grid = n["R"].shape == tuple(r["shape"]) and np.allclose(n["u"][iu], r["u"]) and np.allclose(n["mu"][jm], r["mu"])
    dev = max(float(np.max(np.abs(n[k][np.ix_(iu, jm)] - r[k]))) for k in ("R", "T", "PHI"))
    dinfo = float(np.max(np.abs(n["info"] - r["info"])))
    tol = 1e-9 if not func.endswith("_2b") else 1e-6
    ok = bool(same_grid and dev < tol and dinfo < 1e-12); ok_all &= ok
    print(f"field '{func}': same grid: {same_grid}; largest deviation of the tables R, T, PHI at {iu.size * jm.size} nodes: {dev:.1e}; "
          f"characteristic values (g_e, g_Ne, nu_e, K_e) = {np.round(n['info'], 6)}, deviation {dinfo:.1e}  -> {'OK' if ok else 'DEVIATION'}")
print("RESULT:", "field tables agree" if ok_all else "THERE ARE DEVIATIONS")
sys.exit(0 if ok_all else 1)
