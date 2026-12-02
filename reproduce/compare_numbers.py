"""
Compare newly generated result files with reference files (JSON and text logs), number by number.

Usage: python3 compare_numbers.py [--numbers-only] <reference directory> <new directory> [file ...]
Without a file list all files present in both directories are compared (.json, .txt).

Numbers count as equal if they differ by less than 1e-6 relative or 1e-9 absolute; in text logs they are compared as
printed.  Run times ("123.4 s") are skipped.  Absolute directory names in text logs are removed before the comparison,
because they depend on the working directory.  With --numbers-only the text between the numbers is ignored.
"""
import sys, os, json, re, math

args = sys.argv[1:]
numbers_only = "--numbers-only" in args
args = [a for a in args if a != "--numbers-only"]
ref_dir, new_dir = args[0], args[1]
files = args[2:]
if not files:
    files = sorted(f for f in os.listdir(ref_dir) if f.endswith((".json", ".txt")) and os.path.exists(os.path.join(new_dir, f)))

def flat(o, pre=""):
    if isinstance(o, dict):
        for k in o:
            yield from flat(o[k], f"{pre}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from flat(v, f"{pre}[{i}]")
    else:
        yield pre, o

def close(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    if a == b:
        return True
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= max(1e-9, 1e-6 * max(abs(a), abs(b)))

num = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")
runtime = re.compile(r"\d+\.?\d*\s*s(?=[;\s,\]\)]|$)")
path = re.compile(r"(?<![\w.])/(?:[A-Za-z_][\w.\-]*/)+")     # absolute directory names (depend on the working directory)

def cmp_json(a, b):
    A = dict(flat(json.load(open(a)))); B = dict(flat(json.load(open(b))))
    if numbers_only:
        va = [v for v in A.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        vb = [v for v in B.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        bad = [] if len(va) == len(vb) else [f"number count {len(va)} != {len(vb)}"]
        bad += [f"value {i}: {p} != {q}" for i, (p, q) in enumerate(zip(va, vb)) if not close(p, q)]
        return len(va), bad, max([abs(p - q) for p, q in zip(va, vb) if not (math.isnan(p) or math.isnan(q))] + [0.0])
    bad = [k for k in A if k not in B] + [k for k in B if k not in A]
    n = 0; worst = 0.0
    for k in A:
        if k in B:
            n += 1
            if not close(A[k], B[k]):
                bad.append(f"{k}: {A[k]} != {B[k]}")
            elif isinstance(A[k], (int, float)) and not isinstance(A[k], bool) and A[k] is not None and not math.isnan(A[k]):
                worst = max(worst, abs(A[k] - B[k]))
    return n, bad, worst

def cmp_txt(a, b):
    LA = [runtime.sub("", path.sub("<dir>/", l.rstrip())) for l in open(a, encoding="utf-8", errors="replace")]
    LB = [runtime.sub("", path.sub("<dir>/", l.rstrip())) for l in open(b, encoding="utf-8", errors="replace")]
    bad = []; n = 0
    if len(LA) != len(LB):
        bad.append(f"line count {len(LA)} != {len(LB)}")
    for i, (x, y) in enumerate(zip(LA, LB)):
        nx, ny = num.findall(x), num.findall(y)
        n += len(nx)
        if x == y:              # identical lines (this also covers checksums, whose digits are not numbers)
            continue
        text_differs = (not numbers_only) and num.sub("#", x) != num.sub("#", y)
        if text_differs or len(nx) != len(ny) or any(not close(float(p), float(q)) for p, q in zip(nx, ny)):
            bad.append(f"line {i+1}:\n      reference: {x}\n      new:       {y}")
    return n, bad, 0.0

ok_all = True
print(f"Comparison  reference: {ref_dir}\n            new:       {new_dir}")
for f in files:
    a, b = os.path.join(ref_dir, f), os.path.join(new_dir, f)
    if not os.path.exists(a) or not os.path.exists(b):
        print(f"  {f:60s} MISSING ({'reference' if not os.path.exists(a) else 'new'})"); ok_all = False; continue
    n, bad, worst = (cmp_json if f.endswith(".json") else cmp_txt)(a, b)
    if bad:
        ok_all = False
        print(f"  {f:60s} {n:6d} numbers compared -> {len(bad)} DIFFERENCE(S)")
        for m in bad[:8]:
            print("    ", m)
    else:
        print(f"  {f:60s} {n:6d} numbers compared -> identical" + (f" (largest difference {worst:.1e})" if f.endswith(".json") else ""))
print("RESULT:", "all compared files agree" if ok_all else "THERE ARE DIFFERENCES")
sys.exit(0 if ok_all else 1)
