"""Diagnose AROME memory on the runner: full fetch for all tiles, then the blend, with RSS logging."""
import datetime as dt, logging, sys, threading, time, os
sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
import numpy as np
from agrotime_pipeline.sources import arome, icon_eu
from agrotime_pipeline.build_tiles import load_tiles

def rss():
    with open("/proc/self/status") as fh:
        for l in fh:
            if l.startswith("VmRSS:"): return int(l.split()[1]) / 1e6
def mon():
    while True:
        r = rss(); print(f"[mem] {r:.2f} GB", flush=True)
        if r > 10:
            import faulthandler; faulthandler.dump_traceback(all_threads=True); os._exit(9)
        time.sleep(3)
threading.Thread(target=mon, daemon=True).start()
tiles = load_tiles()
lats = np.concatenate([t.lats() for t in tiles]); lons = np.concatenate([t.lons() for t in tiles])
print("points", lats.size, flush=True)
now = dt.datetime.now(dt.timezone.utc)
ar, st = arome.fetch(lats, lons, now)
print("arome status", st, flush=True)
if ar is not None:
    print("times", len(ar.times), ar.times[:3], ar.times[-3:], flush=True)
    for k, v in ar.fields.items(): print(" ", k, v.shape, v.dtype, flush=True)
print("done", rss())
