"""Diagnose AROME decoding memory on the runner: per GRIB message, log its keys and RSS."""
import datetime as dt, logging, sys, resource
sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
import numpy as np
from agrotime_pipeline import config
from agrotime_pipeline.sources import arome
from agrotime_pipeline.sources.base import http_get, split_grib, peek_grib

def rss():
    with open("/proc/self/status") as fh:
        for l in fh:
            if l.startswith("VmRSS:"): return int(l.split()[1]) / 1e6
now = dt.datetime.now(dt.timezone.utc)
run = arome.find_run(now)
print("run", run, "blocks", config.AROME_BLOCKS, flush=True)
import eccodes
print("eccodes", eccodes.__version__, eccodes.codes_get_api_version(), "numpy", np.__version__, flush=True)
for blk in config.AROME_BLOCKS:
    data = http_get(arome._url(run, blk), None, 300)
    print(f"block {blk}: {len(data)/1e6:.1f} MB, rss {rss():.2f}", flush=True)
    for i, msg in enumerate(split_grib(data)):
        key = peek_grib(msg)
        name = config.AROME_WANTED.get(key)
        if name is None: continue
        h = eccodes.codes_new_from_message(msg)
        info = {k: eccodes.codes_get(h, k) for k in ("shortName", "Ni", "Nj", "packingType", "bitsPerValue", "numberOfValues")}
        before = rss()
        vals = eccodes.codes_get_values(h)
        eccodes.codes_release(h)
        after = rss()
        if after - before > 0.3 or i < 3:
            print(f"  msg {i} {name} {info} len {len(msg)/1e6:.1f} MB values {vals.size} rss {before:.2f}->{after:.2f}", flush=True)
        del vals
        if rss() > 11:
            print("STOP: rss > 11 GB", flush=True); sys.exit(1)
print("done, rss", rss(), "maxrss", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)
