"""Diagnose the memory spike on the runner: full build.run (as daily does) with an RSS monitor that
dumps every thread's stack above 10 GB."""
import datetime as dt, logging, sys, threading, time, os, faulthandler
sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
from agrotime_pipeline import build
from agrotime_pipeline.build_tiles import load_tiles
from agrotime_pipeline.official import load_zones
from agrotime_pipeline.zones import assign

def rss():
    with open("/proc/self/status") as fh:
        for l in fh:
            if l.startswith("VmRSS:"): return int(l.split()[1]) / 1e6
def mon():
    last = 0
    while True:
        r = rss()
        if abs(r - last) > 0.2: print(f"[mem] {r:.2f} GB", flush=True); last = r
        if r > 10:
            print("[mem] >10 GB: stacks follow", flush=True)
            faulthandler.dump_traceback(all_threads=True); os._exit(9)
        time.sleep(1)
threading.Thread(target=mon, daemon=True).start()
tiles = load_tiles()
zmap = assign(tiles, load_zones())
land = {pid for tl in tiles for pid, z in zip(tl.point_ids(), zmap[tl.id]) if z}
res = build.run("site/v1", tiles, now=dt.datetime.now(dt.timezone.utc), only=land)
print("done", rss(), res["meta"]["sources"])
