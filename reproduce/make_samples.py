"""Creates the sample files of reproduce/samples from complete simulation outputs: the first orbits of every run exactly
as stored, the totals of the final states, and a sub-grid of the field tables.
Usage: python3 make_samples.py <directory with sim_*.npz and field_*.npz> <output directory> [M]"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runs import RUNS

src, dst = sys.argv[1], sys.argv[2]
M = int(sys.argv[3]) if len(sys.argv) > 3 else 120
os.makedirs(dst, exist_ok=True)
for tag, p in RUNS.items():
    f = os.path.join(src, f"sim_{tag}.npz")
    if not os.path.exists(f):
        print(f"{tag}: sim_{tag}.npz not found - skipped"); continue
    d = np.load(f); st = d["status"]
    assert st.size == p["N"], (tag, st.size)
    np.savez_compressed(os.path.join(dst, f"sample_sim_{tag}.npz"), OX=d["OX"][:M], OV=d["OV"][:M], cnt=d["cnt"][:M], status=st[:M],
                        a=d["a"][:M], e=d["e"][:M], n_all=np.int64(st.size), status_all=np.array([int((st == k).sum()) for k in (0, 1, 2)]))
    print(f"{tag}: first {M} of {st.size} orbits; final states ok/collision/escaped {[int((st == k).sum()) for k in (0, 1, 2)]}")
for func in ("simple", "mls", "simple_2b"):
    f = os.path.join(src, f"field_{func}.npz")
    if not os.path.exists(f):
        print(f"field_{func}.npz not found - skipped"); continue
    d = np.load(f)
    iu = np.arange(0, d["u"].size, 40); jm = np.arange(0, d["mu"].size, 20)
    np.savez_compressed(os.path.join(dst, f"sample_field_{func}.npz"), iu=iu, jm=jm, u=d["u"][iu], mu=d["mu"][jm], shape=np.array(d["R"].shape),
                        R=d["R"][np.ix_(iu, jm)], T=d["T"][np.ix_(iu, jm)], PHI=d["PHI"][np.ix_(iu, jm)], info=d["info"])
    print(f"field_{func}.npz: {iu.size} x {jm.size} nodes of {d['R'].shape}")
