"""Download of the Gaia DR3 star table used for the independent pair search (ESA Gaia archive, TAP interface).
Selection: parallax > 1 mas, parallax_over_error > 5, G < 19.  One query per HEALPix level-2 pixel (192 chunks, selected
through ranges of source_id).  Output: one npz file per chunk in the target directory; chunks that are already present
are skipped, so that an interrupted download can be continued by calling the script again.
Usage: gaia_download.py <target directory> [number of parallel queries, default 3]"""
import sys, os, time, threading, queue, csv
import numpy as np
import urllib.request, urllib.parse
BASE = "https://gea.esac.esa.int/tap-server/tap"
COLS = ["source_id", "ra", "dec", "parallax", "parallax_error", "pmra", "pmdec", "pmra_error", "pmdec_error", "phot_g_mean_mag", "bp_rp", "ruwe"]
SEL = "parallax > 1 AND parallax_over_error > 5 AND phot_g_mean_mag < 19"
MAXREC = 3000000
def run_chunk(p, outdir):
    a, b = p << 55, (p + 1) << 55
    query = f"SELECT {', '.join(COLS)} FROM gaiadr3.gaia_source WHERE source_id >= {a} AND source_id < {b} AND {SEL}"
    d = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "PHASE": "RUN", "MAXREC": str(MAXREC), "QUERY": query}
    r = urllib.request.urlopen(urllib.request.Request(BASE + "/async", data=urllib.parse.urlencode(d).encode()), timeout=180)
    job = r.geturl(); t0 = time.time()
    while True:
        ph = urllib.request.urlopen(job + "/phase", timeout=120).read().decode().strip()
        if ph in ("COMPLETED", "ERROR", "ABORTED"): break
        if time.time() - t0 > 3000: raise RuntimeError("timeout")
        time.sleep(4)
    if ph != "COMPLETED": raise RuntimeError(ph)
    tmp = os.path.join(outdir, f"chunk_{p:03d}.csv")
    urllib.request.urlretrieve(job + "/results/result", tmp)
    ids = []; cols = [[] for _ in COLS[1:]]
    with open(tmp, newline="") as f:
        rd = csv.reader(f); head = next(rd); assert head == COLS, head
        for row in rd:
            ids.append(int(row[0]))
            for k in range(1, len(COLS)):
                v = row[k]; cols[k - 1].append(float(v) if v != "" else np.nan)
    n = len(ids)
    if n >= MAXREC: raise RuntimeError("row limit reached in chunk %d" % p)
    out = {"source_id": np.array(ids, dtype=np.int64), "ra": np.array(cols[0]), "dec": np.array(cols[1])}
    for k, c in enumerate(COLS[3:]): out[c] = np.array(cols[k + 2], dtype=np.float32)
    np.savez(os.path.join(outdir, f"chunk_{p:03d}.npz"), **out)
    os.remove(tmp)
    return n, time.time() - t0
def worker(q, outdir, lock, log):
    while True:
        try: p = q.get_nowait()
        except queue.Empty: return
        for attempt in range(6):
            try:
                n, dt = run_chunk(p, outdir)
                with lock:
                    log.write(f"{p} {n} {dt:.0f}\n"); log.flush()
                break
            except Exception as e:
                with lock:
                    log.write(f"# chunk {p} attempt {attempt}: {str(e)[:150]}\n"); log.flush()
                time.sleep(20 * (attempt + 1))
if __name__ == "__main__":
    outdir = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    os.makedirs(outdir, exist_ok=True)
    todo = [p for p in range(192) if not os.path.exists(os.path.join(outdir, f"chunk_{p:03d}.npz"))]
    q = queue.Queue()
    for p in todo: q.put(p)
    lock = threading.Lock(); log = open(os.path.join(outdir, "download_log.txt"), "a")
    th = [threading.Thread(target=worker, args=(q, outdir, lock, log)) for _ in range(nw)]
    for t in th: t.start()
    for t in th: t.join()
    log.write("# finished\n"); log.close()
