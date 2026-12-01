"""Figures for the one-day orbit report: world map of fixes and example frames.

  .venv/bin/python orbit/report_assets.py --run orbit/runs/day1 --out orbit/runs/day1/report
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OCEAN = (12, 20, 34)
LAT_MAX, LAT_MIN, DEG_PX = 80.0, -72.0, 0.2
MAP_N, MAP_S = 60.2, -56.0   # the 7,602-tile map database covers only this band


def tile_lat(row, zoom):
    return np.rad2deg(np.arctan(np.sinh(np.pi * (1 - 2 * row / 2 ** zoom))))


def world_mosaic(tiles_dir, cache):
    if os.path.exists(cache):
        return Image.open(cache)
    W, H = int(360 / DEG_PX), int((LAT_MAX - LAT_MIN) / DEG_PX)
    img = Image.new("RGB", (W, H), OCEAN)
    for p in glob.glob(os.path.join(tiles_dir, "**", "*.jpg"), recursive=True):
        tid = [f for f in os.path.basename(p).split("@") if f][8]
        _, r, c = (int(x) for x in tid.split("_"))
        la0, la1 = tile_lat(r, 10), tile_lat(r + 4, 10)
        lo0 = c / 1024 * 360 - 180
        x0, y0 = int((lo0 + 180) / DEG_PX), int((LAT_MAX - la0) / DEG_PX)
        w, h = max(1, round(1.40625 / DEG_PX)), max(1, round((la0 - la1) / DEG_PX))
        if y0 + h < 0 or y0 > H:
            continue
        t = Image.open(p)
        t.draft("RGB", (64, 64))
        img.paste(t.convert("RGB").resize((w, h), Image.BILINEAR), (x0, y0))
    img.save(cache)
    return img


def xy(lat, lon):
    return (lon + 180) / DEG_PX, (LAT_MAX - lat) / DEG_PX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles-dir", default=os.path.join(HERE, "data", "2019_10"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frames = json.load(open(os.path.join(args.run, "orbit_frames.json")))["frames"]
    res = {r["file"]: r for r in json.load(open(os.path.join(args.run, "match_results_orbit.json")))["records"]}

    base = world_mosaic(args.tiles_dir, os.path.join(HERE, "data", "world_mosaic.png"))
    # darken the land a little so the markers carry the eye
    m = Image.blend(base, Image.new("RGB", base.size, OCEAN), 0.35)
    d = ImageDraw.Draw(m, "RGBA")
    # outside the map database: shade and label
    W, H = m.size
    for la0, la1 in ((LAT_MAX, MAP_N), (MAP_S, LAT_MIN)):
        y0, y1 = xy(la0, 0)[1], xy(la1, 0)[1]
        d.rectangle([0, y0, W, y1], fill=(150, 160, 180, 70))
        for x in range(-int(y1 - y0), W, 26):
            d.line([(x, y1), (x + (y1 - y0), y0)], fill=(200, 210, 225, 45), width=2)
    # ground track: night faint, day sea a little brighter
    prev = None
    for f in frames:
        p = xy(f["lat"], f["lon"])
        if prev and abs(p[0] - prev[0]) < 400 and LAT_MIN < f["lat"] < LAT_MAX:
            col = (150, 170, 200, 70) if f["sun_deg"] >= 10 else (150, 170, 200, 22)
            d.line([prev, p], fill=col, width=2)
        prev = p
    for f in frames:   # daylight photos outside the map: hollow grey squares
        if f["sun_deg"] >= 10 and not (MAP_S <= f["lat"] <= MAP_N) and LAT_MIN < f["lat"] < LAT_MAX:
            x, y = xy(f["lat"], f["lon"])
            d.rectangle([x - 6, y - 6, x + 6, y + 6], outline=(215, 222, 235, 230), width=2)
    for f in frames:
        if not f.get("rendered") or not (MAP_S <= f["lat"] <= MAP_N):
            continue
        r = res[f["file"]]
        x, y = xy(f["lat"], f["lon"])
        s = 7
        if r["fix"]:
            d.rectangle([x - s, y - s, x + s, y + s], fill=(94, 234, 212, 235), outline=(8, 40, 36, 255), width=2)
        else:
            d.rectangle([x - s, y - s, x + s, y + s], fill=(251, 146, 120, 235), outline=(60, 20, 12, 255), width=2)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
    for la, txt in ((MAP_N + 7, "NOT IN THE MAP  (above 60° N): no fix possible"),
                    (MAP_S - 7.5, "NOT IN THE MAP  (below 56° S): no fix possible")):
        y = xy(la, 0)[1] - 13
        bb = d.textbbox((W / 2, y), txt, font=font, anchor="mt")
        d.rounded_rectangle([bb[0] - 14, bb[1] - 8, bb[2] + 14, bb[3] + 8], radius=8, fill=(12, 20, 34, 235))
        d.text((W / 2, y), txt, font=font, fill=(235, 240, 248, 255), anchor="mt")
    m.save(os.path.join(args.out, "world_fixes.png"), optimize=True)

    # example frames with their tie points
    picks = {
        "fix": ["North Africa / Sahara", "South America", "Middle East", "East Asia"],
        "nofix": ["Russia / Central Asia", "North America", "Europe", "Sub-Saharan Africa"],
    }
    examples = []
    for kind, regions in picks.items():
        for reg in regions:
            cand = [f for f in frames if f.get("rendered") and f["region"] == reg
                    and res[f["file"]]["fix"] == (kind == "fix")]
            if not cand:
                continue
            f = max(cand, key=lambda f: f["land"]) if kind == "fix" else max(cand, key=lambda f: f["land"])
            r = res[f["file"]]
            im = Image.open(os.path.join(args.run, "queries", f["file"])).convert("RGB")
            dd = ImageDraw.Draw(im)
            for u, v, *_ in (r.get("tie_points") or []):
                dd.ellipse([u - 7, v - 7, u + 7, v + 7], outline=(94, 234, 212), width=3)
            im = im.resize((360, 360), Image.LANCZOS)
            name = f"{kind}_{f['stub']}.jpg"
            im.save(os.path.join(args.out, name), quality=82)
            examples.append({"kind": kind, "img": name, "region": reg, "terrain": f["terrain"],
                             "lat": round(f["lat"], 1), "lon": round(f["lon"], 1), "inliers": r["best_inliers"],
                             "tie_km": r.get("tie_error_km"), "points": len(r.get("tie_points") or [])})
    json.dump(examples, open(os.path.join(args.out, "examples.json"), "w"), indent=1)
    print("ok", len(examples))


if __name__ == "__main__":
    main()
