#!/usr/bin/env python3
"""
Turn the receiver output of one catalog scenario into fake 'observations'.

Writes one MiniSEED file per TABOO station that matches a receiver, plus a copy
of the station metadata. Running search_catalog_for_best_fit_model.py on this
directory must return the chosen scenario with a variance reduction of ~100 %.
This is an end-to-end check of the catalog and the search script.
"""
import argparse
import glob
import os
import shutil

import numpy as np
from obspy import Stream, Trace, UTCDateTime, read_inventory
from pyproj import Transformer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("eq_time", help="YYYY,MM,DD,HH,MM,SS.S, same value as for the search script")
parser.add_argument("metadata_xml", help="StationXML file, e.g. TABOO_waveforms/_NFOTABOO_metadata.xml")
parser.add_argument("scenario_dir", help="catalog scenario directory, e.g. .../sdl_100runs/0042")
parser.add_argument("output_dir", help="new directory for the fake observations")
parser.add_argument("--delay", type=float, default=0.0, help="optional time shift of the fake observations in s")
args = parser.parse_args()

vals = [float(x) for x in args.eq_time.split(",")]
eq_time = UTCDateTime(*[int(v) for v in vals[:5]], vals[5])

inventory = read_inventory(args.metadata_xml)
stations = {sta.code: (net.code, sta.longitude, sta.latitude) for net in inventory for sta in net}
# same projection and tolerance as matchStation2Receiver in the search script
to_lonlat = Transformer.from_crs("epsg:32633", "epsg:4326", always_xy=True)

os.makedirs(args.output_dir, exist_ok=True)
shutil.copy(args.metadata_xml, args.output_dir)

written = 0
for fn in sorted(glob.glob(os.path.join(args.scenario_dir, "*receiver*"))):
    with open(fn) as fid:
        fid.readline()
        variables = [v.strip().strip('"') for v in fid.readline()[11:].split(",")]
        x, y = float(fid.readline().split()[2]), float(fid.readline().split()[2])
        fid.readline()
        data = np.loadtxt(fid)
    lon, lat = to_lonlat.transform(x, y)
    match = [c for c, (_, slon, slat) in stations.items()
             if abs(lon - slon) < 2e-3 and abs(lat - slat) < 2e-3]
    if not match:
        continue
    code = match[-1]
    t = data[:, variables.index("Time")]
    dt = float(np.mean(np.diff(t)))
    # v1, v2, v3 are compared with E, N, Z in the search script
    traces = [
        Trace(data=data[:, variables.index(v)].astype("float32"),
              header=dict(network=stations[code][0], station=code, channel=f"HH{c}",
                          starttime=eq_time + t[0] + args.delay, delta=dt))
        for v, c in (("v1", "E"), ("v2", "N"), ("v3", "Z"))
    ]
    Stream(traces).write(os.path.join(args.output_dir, f"{stations[code][0]}_{code}_synthetic.mseed"), format="MSEED")
    written += 1

print(f"{written} stations written to {args.output_dir}")
