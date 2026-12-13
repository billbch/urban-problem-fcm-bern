"""Build data/bern_osm.npz: an offline copy of the OpenStreetMap features the app needs for Bern.

The public Overpass servers are slow or busy, so the app reads this file instead of querying
them on every click. Re-run to refresh the data:

    .venv/bin/python tools/build_osm_cache.py            # download from Overpass
    .venv/bin/python tools/build_osm_cache.py raw.json   # or use a saved Overpass response

Data: (c) OpenStreetMap contributors, ODbL.
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from context import BERN_BBOX, VULNERABLE  # noqa: E402

S, W, N, E = BERN_BBOX
B = f"{S},{W},{N},{E}"
QUERY = f"""[out:json][timeout:180];
(nwr[amenity~"^({'|'.join(VULNERABLE)})$"]({B}););out center;
(node[highway=bus_stop]({B});node[railway=tram_stop]({B});node[public_transport=stop_position]({B}););out;
way[highway]({B});out tags geom;"""
ENDPOINTS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass-api.de/api/interpreter"]


def download():
    data = urllib.parse.urlencode({"data": QUERY}).encode()
    for url in ENDPOINTS:
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "urban-problem-fcm-student-project"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except Exception as exc:
            print(f"{url} failed: {exc}")
    raise SystemExit("no Overpass server answered")


raw = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else download()
vul, stops, seg, road_types = [], [], [], []
for e in raw["elements"]:
    t = e.get("tags", {})
    if t.get("amenity") in VULNERABLE:
        c = e.get("center") or {"lat": e.get("lat"), "lon": e.get("lon")}
        if c["lat"] is not None:
            vul.append((c["lat"], c["lon"], f"{t['amenity']}: {t.get('name', 'unnamed')}"))
    elif e["type"] == "node":
        stops.append((e["lat"], e["lon"], t.get("name", str(e["id"]))))
    elif e["type"] == "way" and "highway" in t and "geometry" in e:
        if t["highway"] not in road_types:
            road_types.append(t["highway"])
        k = road_types.index(t["highway"])
        g = e["geometry"]
        for a, b in zip(g[:-1], g[1:]):
            seg.append((a["lat"], a["lon"], b["lat"], b["lon"], k))

seg = np.array(seg, dtype=np.float64)
np.savez_compressed(
    ROOT / "data" / "bern_osm.npz",
    vul_xy=np.array([v[:2] for v in vul], dtype=np.float32), vul_label=np.array([v[2] for v in vul]),
    stop_xy=np.array([s[:2] for s in stops], dtype=np.float32), stop_name=np.array([s[2] for s in stops]),
    seg_xy=seg[:, :4].astype(np.float32), seg_type=seg[:, 4].astype(np.int16), road_types=np.array(road_types),
    timestamp=np.array(raw.get("osm3s", {}).get("timestamp_osm_base", "")),
)
print(f"{len(vul)} vulnerable sites, {len(stops)} stop nodes, {len(seg)} street segments, {len(road_types)} street types")
