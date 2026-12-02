"""Writes the list of the independently selected pairs (retained classes, 2-80 kAU) as a compressed CSV table.
Usage: ind_export.py <work_dir> <output.csv.gz>

Columns: Gaia DR3 source identifiers of the two components (component 1 is the brighter one), Galactic coordinates
(degrees), parallaxes and their errors (mas), G magnitudes, angular separation (arcsec), projected separation (AU),
tangential velocity difference and its uncertainty (km/s), total mass estimate (solar masses), number of co-moving
neighbours within 5 pc, index of the class (separation x sigma_dv x latitude) of the purity control."""
import sys, gzip, io
import numpy as np

wd, out = sys.argv[1], sys.argv[2]
d = np.load(f"{wd}/ind_pairs.npz")
sel = np.flatnonzero(d["sel"])
sel = sel[np.argsort(d["id1"][sel], kind="stable")]
cols = [("source_id_1", "id1", "%d"), ("source_id_2", "id2", "%d"), ("l_1", "l1", "%.7f"), ("b_1", "b1", "%.7f"), ("l_2", "l2", "%.7f"), ("b_2", "b2", "%.7f"),
        ("parallax_1", "p1", "%.4f"), ("parallax_2", "p2", "%.4f"), ("parallax_error_1", "e1", "%.4f"), ("parallax_error_2", "e2", "%.4f"),
        ("phot_g_mean_mag_1", "G1", "%.3f"), ("phot_g_mean_mag_2", "G2", "%.3f"), ("theta_arcsec", "th", "%.3f"), ("s_au", "s", "%.1f"),
        ("dv_kms", "dv", "%.4f"), ("sigma_dv_kms", "sg", "%.4f"), ("mass_tot_msun", "mt", "%.3f"), ("n_neighbours", "nb", "%d"), ("class_index", "cls", "%d")]
buf = io.StringIO()
buf.write(",".join(c[0] for c in cols) + "\n")
arrs = [d[c[1]][sel] for c in cols]; fmt = ",".join(c[2] for c in cols) + "\n"
for row in zip(*arrs):
    buf.write(fmt % row)
with open(out, "wb") as f:
    with gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:        # no time stamp: identical bytes on every run
        g.write(buf.getvalue().encode("ascii"))
print(f"{sel.size} pairs written to {out}; of these {int(((d['s'][sel] >= 10000) & (d['s'][sel] < 80000)).sum())} with 10-80 kAU")
