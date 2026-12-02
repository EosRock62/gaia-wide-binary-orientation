"""Joins the outputs of several simulation runs of the same kind (run-by-run concatenation of all per-binary arrays),
so that the analysis scripts can evaluate them together.
Usage: combine_runs.py <new tag> <tag> <tag> [<tag> ...]"""
import os as _os, sys as _sys
_WBO = _os.environ.get("WBO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np

new, tags = _sys.argv[1], _sys.argv[2:]
parts = [np.load(_WBO + f"/out/sim_{t}.npz") for t in tags]
keys = [k for k in parts[0].files if all(k in p.files for p in parts)]
assert all(p["OX"].shape[1:] == parts[0]["OX"].shape[1:] for p in parts), "runs with different numbers of samples per orbit"
out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
np.savez_compressed(_WBO + f"/out/sim_{new}.npz", **out)
print(f"{new}: {' + '.join(tags)} -> {out['status'].size} binaries; status ok/collision/escaped: "
      f"{[int((out['status'] == k).sum()) for k in (0, 1, 2)]}")
