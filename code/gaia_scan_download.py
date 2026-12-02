"""Download of the scan-direction statistics of a reference subset of Gaia DR3 sources (ESA Gaia archive, TAP interface),
used by opt_close.py.  Selection: the star-table selection (parallax > 1 mas, parallax_over_error > 5, G < 19) restricted to 20 slices of
the column random_index (random_index < 400,000,000), i.e. a random 22 per cent of the star table.  Columns: source_id, Galactic coordinates,
scan_direction_strength_k2, scan_direction_mean_k2 (strength and mean position angle of the second harmonic of the
distribution of scan directions over the source).  Output: one npz file per slice in the target directory; slices that
are already present are skipped, so that an interrupted download can be continued by calling the script again.
Usage: gaia_scan_download.py <target directory>"""
import sys, os, time, threading, queue
import numpy as np
import urllib.request, urllib.parse
BASE = "https://gea.esac.esa.int/tap-server/tap"
COLS = ["source_id", "l", "b", "scan_direction_strength_k2", "scan_direction_mean_k2"]
SEL = "parallax > 1 AND parallax_over_error > 5 AND phot_g_mean_mag < 19"
WIDTH, NSLICE = 20000000, 20
def run_slice(k, outdir):
    query = f"SELECT {', '.join(COLS)} FROM gaiadr3.gaia_source WHERE random_index >= {k * WIDTH} AND random_index < {(k + 1) * WIDTH} AND {SEL}"
    d = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "PHASE": "RUN", "MAXREC": "3000000", "QUERY": query}
    r = urllib.request.urlopen(urllib.request.Request(BASE + "/async", data=urllib.parse.urlencode(d).encode()), timeout=180)
    job = r.geturl(); t0 = time.time()
    while True:
        ph = urllib.request.urlopen(job + "/phase", timeout=120).read().decode().strip()
        if ph in ("COMPLETED", "ERROR", "ABORTED"): break
        if time.time() - t0 > 3000: raise RuntimeError("timeout")
        time.sleep(5)
    if ph != "COMPLETED": raise RuntimeError(ph)
    tmp = os.path.join(outdir, f"scan_{k:02d}.csv")
    urllib.request.urlretrieve(job + "/results/result", tmp)
    with open(tmp) as f:
        assert f.readline().strip().split(",") == COLS
    a = np.genfromtxt(tmp, delimiter=",", skip_header=1, dtype=[("sid", "i8"), ("l", "f8"), ("b", "f8"), ("s2", "f4"), ("m2", "f4")])
    np.savez(os.path.join(outdir, f"scan_{k:02d}.npz"), sid=a["sid"], l=a["l"], b=a["b"], s2=a["s2"], m2=a["m2"])
    os.remove(tmp)
    return a.size, time.time() - t0
def worker(q, outdir, lock, log):
    while True:
        try: k = q.get_nowait()
        except queue.Empty: return
        for attempt in range(6):
            try:
                n, dt = run_slice(k, outdir)
                with lock:
                    log.write(f"{k} {n} {dt:.0f}\n"); log.flush()
                break
            except Exception as e:
                with lock:
                    log.write(f"# slice {k} attempt {attempt}: {str(e)[:150]}\n"); log.flush()
                time.sleep(20 * (attempt + 1))
if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    q = queue.Queue()
    for k in range(NSLICE):
        if not os.path.exists(os.path.join(outdir, f"scan_{k:02d}.npz")): q.put(k)
    lock = threading.Lock(); log = open(os.path.join(outdir, "download_log.txt"), "a")
    th = [threading.Thread(target=worker, args=(q, outdir, lock, log)) for _ in range(2)]
    for t in th: t.start()
    for t in th: t.join()
    log.write("# finished\n"); log.close()
