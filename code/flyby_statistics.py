"""Supplementary statistic of the runs with tides and fly-bys: number of fly-bys drawn per binary, separately for the
fate of the binaries.

Background: run_sim_E.py prints only the median over ALL binaries.  Fly-bys are drawn within
b_max = clip(4 r, 0.3 pc, 2 pc); their number therefore grows with the instantaneous separation r of the binary.
Disrupted binaries and binaries that have become wide receive more (and on average weaker) fly-bys.

Usage: flyby_statistics.py <directory with sim_<tag>.npz> [tag ...]        (default: E_main E_dens3)
"""
import sys
import numpy as np

RM_PC = 0.03733                      # MOND radius for 1.2 solar masses in pc (as in run_sim_E.py)
B_LO, B_HI, BFAC = 0.3, 2.0, 4.0     # limits of b_max in pc and factor (as in run_sim_E.py)

d = sys.argv[1]
tags = sys.argv[2:] or ["E_main", "E_dens3"]
for tag in tags:
    z = np.load(f"{d}/sim_{tag}.npz")
    st = z["status"]; nk = z["nkick"]
    bound, coll, esc = st == 0, st == 1, st == 2
    print(f"== {tag}: binaries {st.size}")
    print(f"   fly-bys per binary (median): all {np.median(nk):.1f}; remained bound {np.median(nk[bound]):.1f} ({int(bound.sum())} binaries); "
          f"collision {np.median(nk[coll]):.1f} ({int(coll.sum())}); escaped {np.median(nk[esc]):.1f} ({int(esc.sum())})")
    r = np.linalg.norm(z["OX"][bound].astype(float), axis=2)        # separations at the sampling times in r_M
    cnt = z["cnt"][bound]
    filled = np.arange(r.shape[1])[None, :] < cnt[:, None]
    rr = r[filled]
    bmax = np.clip(BFAC * rr * RM_PC, B_LO, B_HI)
    print(f"   binaries that remained bound: median separation at the sampling times {np.median(rr):.3f} r_M; "
          f"mean b_max^2 {np.mean(bmax ** 2):.4f} pc^2; fraction with b_max at the upper limit {np.mean(BFAC * rr * RM_PC > B_HI):.4f}")
