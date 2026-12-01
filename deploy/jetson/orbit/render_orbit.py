"""Render one day of Argus orbits as a localization test set: which regions give a fix.

Orbit: circular, 600 km, sun-synchronous (97.8 deg), two-body + J2, nadir camera, descending
over the day side at ~10:30 local time. Every --capture-s seconds, if the Sun is more than
--min-sun-deg above the horizon at the sub-satellite point, a 1024 x 1024 frame is rendered:
every pixel (2 x 2 supersampled) is ray-cast to the WGS84 ellipsoid and coloured from the
2019 zoom-10 Sentinel-2 cloudless tiles (a different year and zoom from the 2021 zoom-9
database the pipeline searches). Ground points with no tile are open sea; they are filled
with a flat sea colour. Frames with less than --min-land land are logged but not rendered.

Output (same layout as prepare_geotiff_set.py, for e2e_match.py on the Jetson):
  OUT/queries/*.jpg, OUT/queries.json (centre + correct database tiles, IoU >= 0.2)
  OUT/orbit_frames.json: every day-side frame (lat, lon, land fraction, terrain, region, rendered?)

  .venv/bin/python orbit/render_orbit.py --out orbit/runs/day1
Then copy OUT to the Jetson, link db_vecs.npy and db_tiles.json from e2e_alps_full, and run
  D=../orbit_day1 ./run_match_full.sh orbit --top-k 10 --tile-pack ../tile_feats_pack \
      --search-on-gpu --lightglue-trt ../lightglue_sift_k1024_fp16.trt --stop-inliers 30
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import OrderedDict
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "od"))
from simulate_pass import (ecef_to_eci, ecef_to_geodetic, initial_state, nadir_attitude,  # noqa: E402
                           ray_ellipsoid, rk4)

TILE_PX = 800          # tile image size; each tile is 4 x 4 slippy-map tiles
SEA_RGB = (18, 34, 58)


# ---------- slippy-map tiles ----------
def merc_xy(lat, lon, zoom):
    """Slippy-map tile coordinates (fractional) at this zoom."""
    n = 2 ** zoom
    lat = np.clip(lat, -85.0, 85.0)
    x = (lon + 180.0) / 360.0 * n
    y = (1 - np.arcsinh(np.tan(np.deg2rad(lat))) / np.pi) / 2 * n
    return x, y


def tile_lat(row, zoom):
    return np.rad2deg(np.arctan(np.sinh(np.pi * (1 - 2 * row / 2 ** zoom))))


def tile_polygon(zoom, row, col):
    """(lat, lon) corners of a 4 x 4 block starting at (row, col)."""
    n = 2 ** zoom
    la0, la1 = tile_lat(row, zoom), tile_lat(row + 4, zoom)
    lo0, lo1 = col / n * 360 - 180, (col + 4) / n * 360 - 180
    return Polygon([(lo0, la0), (lo1, la0), (lo1, la1), (lo0, la1)])


class TileSource:
    def __init__(self, tiles_dir, zoom=10, cache=300):
        self.zoom = zoom
        self.paths = {}
        for p in glob.glob(os.path.join(tiles_dir, "**", "*.jpg"), recursive=True):
            tid = [f for f in os.path.basename(p).split("@") if f][8]   # e.g. 10_0508_0542
            _, r, c = tid.split("_")
            self.paths[(int(r), int(c))] = p
        self.cache, self.cache_n = OrderedDict(), cache

    def img(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        arr = np.asarray(Image.open(self.paths[key]).convert("RGB").resize((TILE_PX, TILE_PX)))
        self.cache[key] = arr
        if len(self.cache) > self.cache_n:
            self.cache.popitem(last=False)
        return arr

    def sample(self, lat, lon):
        """RGB for each ground point; mask of points that had a tile."""
        x, y = merc_xy(lat, lon, self.zoom)
        n = 2 ** self.zoom
        x = np.mod(x, n)
        out = np.zeros((len(lat), 3), np.uint8)
        done = np.zeros(len(lat), bool)
        r0 = 2 * np.floor((y - 1) / 2).astype(int)        # point sits in the middle half of tile r0
        c0 = 2 * np.floor((x - 1) / 2).astype(int)
        r_alt = np.where(y - r0 < 2, r0 - 2, r0 + 2)       # the overlapping neighbour
        c_alt = np.where(x - c0 < 2, c0 - 2, c0 + 2)
        for rr, cc in ((r0, c0), (r_alt, c0), (r0, c_alt), (r_alt, c_alt)):
            todo = np.flatnonzero(~done)
            if not len(todo):
                break
            keys = rr[todo] * 100000 + cc[todo]
            for k in np.unique(keys):
                key = (int(k // 100000), int(k % 100000))
                if key not in self.paths:
                    continue
                sel = todo[keys == k]
                a = self.img(key)
                px = np.clip(((x[sel] - key[1]) / 4 * TILE_PX).astype(int), 0, TILE_PX - 1)
                py = np.clip(((y[sel] - key[0]) / 4 * TILE_PX).astype(int), 0, TILE_PX - 1)
                out[sel] = a[py, px]
                done[sel] = True
        return out, done


# ---------- Sun, regions, terrain ----------
def sun_elevation_deg(lat, lon, unix_s):
    t = datetime.fromtimestamp(unix_s, timezone.utc)
    doy = t.timetuple().tm_yday
    decl = 23.44 * math.sin(2 * math.pi * (284 + doy) / 365)
    utc_h = t.hour + t.minute / 60 + t.second / 3600
    sub_lon = -(utc_h - 12) * 15
    la, lo, d, so = map(math.radians, (lat, lon, decl, sub_lon))
    cosz = math.sin(la) * math.sin(d) + math.cos(la) * math.cos(d) * math.cos(lo - so)
    return 90 - math.degrees(math.acos(max(-1, min(1, cosz))))


REGIONS = [  # (name, lat_min, lat_max, lon_min, lon_max), first match wins
    ("Europe", 35, 72, -25, 45),
    ("North Africa / Sahara", 10, 37, -20, 35),
    ("Middle East", 12, 42, 35, 63),
    ("Sub-Saharan Africa", -36, 10, -20, 52),
    ("Russia / Central Asia", 42, 78, 45, 180),
    ("South Asia", 5, 37, 63, 92),
    ("East Asia", 18, 55, 92, 150),
    ("Southeast Asia", -11, 18, 92, 155),
    ("Australia / Oceania", -48, -11, 110, 180),
    ("North America", 15, 75, -170, -50),
    ("Central America / Caribbean", 7, 23, -118, -59),
    ("South America", -56, 13, -82, -34),
]


def region_of(lat, lon):
    for name, a, b, c, d in REGIONS:
        if a <= lat <= b and c <= lon <= d:
            return name
    return "Other / ocean"


def terrain_of(img, land_mask):
    """Rough surface type from the land pixels' colour."""
    if land_mask.mean() < 0.2:
        return "sea"
    px = img.reshape(-1, 3)[land_mask.ravel()].astype(float)
    r, g, b = px.mean(axis=0)
    bright = (r + g + b) / 3
    sat = (max(r, g, b) - min(r, g, b)) / max(1.0, max(r, g, b))
    if bright > 190 and sat < 0.12:
        return "snow / ice"
    if r > g * 1.08 and bright > 110:
        return "desert / dry"
    if g >= r:
        return "vegetated"
    return "mixed / dry"


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles-dir", default=os.path.join(HERE, "data", "2019_10"))
    ap.add_argument("--db-tiles", default=os.path.join(HERE, "data", "db_tiles.json"))
    ap.add_argument("--start", default="2026-09-22T00:00:00Z", help="equinox: both hemispheres lit")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--capture-s", type=int, default=60)
    ap.add_argument("--alt-km", type=float, default=600.0)
    ap.add_argument("--inc-deg", type=float, default=97.8)
    ap.add_argument("--lon0", type=float, default=-22.5,
                    help="ascending-node longitude at --start (00:00 UTC, -22.5 -> 10:30 descending day side)")
    ap.add_argument("--fx", type=float, default=3548.0 * 1024 / 2592)
    ap.add_argument("--min-sun-deg", type=float, default=10.0)
    ap.add_argument("--min-land", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0, help="render at most N frames (0 = all)")
    args = ap.parse_args()
    out = args.out
    os.makedirs(os.path.join(out, "queries"), exist_ok=True)

    src = TileSource(args.tiles_dir)
    db = json.load(open(args.db_tiles))
    db_polys, db_bb = [], []
    for t in db:
        _, r, c = t["tile_id"].split("@")[0].split("_")
        p = tile_polygon(9, int(r), int(c))
        db_polys.append(p)
        db_bb.append(p.bounds)
    db_bb = np.array(db_bb)
    print(f"{len(src.paths)} source tiles | {len(db)} database tiles")

    unix0 = datetime.fromisoformat(args.start.replace("Z", "+00:00")).timestamp()
    r, v = initial_state(0.0, args.lon0, args.alt_km, args.inc_deg, True, unix0)
    W, SS = 1024, 2
    Wr = W * SS
    cs = (Wr - 1) / 2
    uu, vv = np.meshgrid(np.arange(Wr), np.arange(Wr))
    rays = np.stack([(uu - cs) / (args.fx * SS), (vv - cs) / (args.fx * SS), np.ones_like(uu, float)], -1).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)

    n_steps = int(args.hours * 3600)
    frames, qmeta, rendered = [], [], 0
    t = 0
    while t <= n_steps:
        if t % args.capture_s == 0:
            unix = unix0 + t
            C = ecef_to_eci(unix)
            pos_ecef = C.T @ r
            nlat, nlon = ecef_to_geodetic(pos_ecef)
            nlat, nlon = float(nlat), float(nlon)
            sun = sun_elevation_deg(nlat, nlon, unix)
            rec = {"stub": f"orb_t{t:06d}", "t": t, "unix_s": unix, "lat": nlat, "lon": nlon,
                   "orbit": int(t // (2 * math.pi * math.sqrt((6378.137 + args.alt_km) ** 3 / 398600.4418))),
                   "sun_deg": round(sun, 1), "region": region_of(nlat, nlon), "rendered": False}
            if sun >= args.min_sun_deg and (not args.limit or rendered < args.limit):
                R = C.T @ nadir_attitude(r, v)
                ground = ray_ellipsoid(pos_ecef, rays @ R.T)
                lat, lon = ecef_to_geodetic(ground)
                rgb, land = src.sample(lat, lon)
                rgb[~land] = SEA_RGB
                img = rgb.reshape(W, SS, W, SS, 3).mean(axis=(1, 3)).astype(np.uint8)
                landm = land.reshape(W, SS, W, SS).mean(axis=(1, 3)) > 0.5
                rec["land"] = round(float(landm.mean()), 3)
                rec["terrain"] = terrain_of(img, landm)
                if rec["land"] >= args.min_land:
                    la, lo = lat.reshape(Wr, Wr), lon.reshape(Wr, Wr)
                    e = Wr - 1
                    corners = [[la[e, 0], lo[e, 0]], [la[0, 0], lo[0, 0]], [la[0, e], lo[0, e]], [la[e, e], lo[e, e]]]
                    qp = Polygon([(b, a) for a, b in corners]).convex_hull
                    x0, y0, x1, y1 = qp.bounds
                    m = (db_bb[:, 0] <= x1) & (db_bb[:, 2] >= x0) & (db_bb[:, 1] <= y1) & (db_bb[:, 3] >= y0)
                    pos = []
                    for i in np.flatnonzero(m):
                        u = qp.union(db_polys[i]).area
                        if u > 0 and qp.intersection(db_polys[i]).area / u >= 0.2:
                            pos.append(int(i))
                    c = np.mean(corners, axis=0)
                    fields = [f"{float(x):.6f}" for ll in corners for x in ll]
                    name = "@" + "@".join(fields + [rec["stub"], "20190101", f"{c[0]:.1f}", f"{c[1]:.1f}", "0", "0"]) + "@.jpg"
                    Image.fromarray(img).save(os.path.join(out, "queries", name), quality=95)
                    qmeta.append({"file": name, "centre": [float(c[0]), float(c[1])], "positives": pos, "t": t})
                    rec.update(rendered=True, file=name, positives=len(pos))
                    rendered += 1
                print(f"{rec['stub']} orbit {rec['orbit']} {nlat:6.1f} {nlon:7.1f} sun {sun:5.1f} "
                      f"land {rec['land']:.2f} {rec['terrain']:13s} {rec['region']}"
                      + (f" -> rendered, {rec.get('positives')} db tiles" if rec["rendered"] else ""), flush=True)
            frames.append(rec)
        r, v = rk4(r, v, 1.0)
        t += 1
    json.dump(qmeta, open(os.path.join(out, "queries.json"), "w"))
    json.dump({"settings": vars(args), "frames": frames}, open(os.path.join(out, "orbit_frames.json"), "w"), indent=1)
    day = [f for f in frames if f["sun_deg"] >= args.min_sun_deg]
    print(f"{len(frames)} frames, {len(day)} on the day side, {rendered} rendered (land >= {args.min_land}) -> {out}")


if __name__ == "__main__":
    main()
