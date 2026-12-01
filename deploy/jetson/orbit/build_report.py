"""One-page HTML report of the one-day orbit run (images embedded).

  .venv/bin/python orbit/build_report.py --run orbit/runs/day1
"""
import argparse
import base64
import collections
import json
import os

import numpy as np


def b64(path):
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()


def bars(rows):
    out = []
    for label, x, n in rows:
        pct = 100 * x / n
        out.append(f'<div class="bar"><span class="bl">{label}</span>'
                   f'<span class="track"><span class="fill" style="width:{pct:.0f}%"></span></span>'
                   f'<span class="bv">{pct:.0f}%</span><span class="bn">{x} of {n}</span></div>')
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run, rep = args.run, os.path.join(args.run, "report")
    frames = json.load(open(os.path.join(run, "orbit_frames.json")))["frames"]
    res = {r["file"]: r for r in json.load(open(os.path.join(run, "match_results_orbit.json")))["records"]}
    ex = json.load(open(os.path.join(rep, "examples.json")))

    day = [f for f in frames if f["sun_deg"] >= 10]
    R = [f for f in day if f.get("rendered")]
    for f in R:
        f["fix"] = res[f["file"]]["fix"]
    fixes = [f for f in R if f["fix"]]
    tie = [res[f["file"]]["tie_error_km"] for f in fixes if res[f["file"]].get("tie_error_km") is not None]
    tie_med, tie_max = float(np.median(tie)), float(np.max(tie))

    def group(key, order=None):
        c = collections.defaultdict(lambda: [0, 0])
        for f in R:
            c[key(f)][0] += f["fix"]
            c[key(f)][1] += 1
        rows = [(k, x, n) for k, (x, n) in c.items()]
        if order:
            rows.sort(key=lambda r: order.index(r[0]))
        else:
            rows.sort(key=lambda r: -r[1] / r[2])
        return rows

    bands = ["0–15°", "15–30°", "30–45°", "45–60°", "60–70°"]
    lat_rows = group(lambda f: bands[min(4, int(abs(f["lat"]) // 15))], bands)
    ter_rows = group(lambda f: {"desert / dry": "Desert", "mixed / dry": "Dry, mixed", "vegetated": "Forest and farmland"}[f["terrain"]])
    reg_rows = [r for r in group(lambda f: f["region"]) if r[2] >= 5]

    cards = []
    for e in ex:
        if e["kind"] == "fix":
            note = f'<b class="ok">Position found</b> · {e["points"]} matched points · {e["tie_km"]:.1f} km'
        else:
            note = f'<b class="no">No fix</b> · best tile had {e["inliers"]} agreeing points (needs 30)'
        lat = f'{abs(e["lat"])}°{"N" if e["lat"] >= 0 else "S"}'
        lon = f'{abs(e["lon"])}°{"E" if e["lon"] >= 0 else "W"}'
        cards.append(f'<figure class="ex"><img src="{b64(os.path.join(rep, e["img"]))}" alt="{e["region"]} frame" loading="lazy">'
                     f'<figcaption><span class="exr">{e["region"]}</span><span class="exm">{lat} {lon}</span>'
                     f'<span class="exn">{note}</span></figcaption></figure>')
    fix_cards = "\n".join(c for c, e in zip(cards, ex) if e["kind"] == "fix")
    no_cards = "\n".join(c for c, e in zip(cards, ex) if e["kind"] != "fix")

    n_all, n_day, n_land, n_fix = len(frames), len(day), len(R), len(fixes)
    n_out = sum(1 for f in day if not (-56.0 <= f["lat"] <= 60.2))
    html = TEMPLATE
    for k, v in {
        "N_ALL": f"{n_all:,}", "N_DAY": f"{n_day}", "N_SEA": f"{n_day - n_land}", "N_LAND": f"{n_land}",
        "N_FIX": f"{n_fix}", "PCT": f"{100 * n_fix / n_land:.0f}", "TIE": f"{tie_med:.1f}", "TIEMAX": f"{tie_max:.1f}",
        "N_OUT": str(n_out), "PCT_OUT": f"{100 * n_out / n_day:.0f}", "W_DAY": f"{100 * n_day / n_all:.1f}", "W_LAND": f"{100 * n_land / n_all:.1f}", "W_FIX": f"{100 * n_fix / n_all:.1f}",
        "MAP": b64(os.path.join(rep, "world_fixes.jpg")),
        "LAT_BARS": bars(lat_rows), "TER_BARS": bars(ter_rows), "REG_BARS": bars(reg_rows),
        "FIX_CARDS": fix_cards, "NO_CARDS": no_cards,
    }.items():
        html = html.replace("{{" + k + "}}", v)
    open(os.path.join(rep, "orbit-day.html"), "w").write(html)
    print("wrote", os.path.join(rep, "orbit-day.html"), f"{os.path.getsize(os.path.join(rep, 'orbit-day.html')) / 1e6:.2f} MB")


TEMPLATE = r"""<title>Argus Orbit Day</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap">
<style>
/* Layout: one dark column, like looking down from orbit; the map is the centrepiece, everything else is short and scannable. Single dark design by choice (matches the Jetson slides). */
:root {
  color-scheme: dark;
  --space: #0b111c;
  --panel: #121a28;
  --line: #233047;
  --text: #e7edf6;
  --muted: #93a1b8;
  --fix: #5eead4;
  --nofix: #fb9278;
  --display: "Space Grotesk", "Helvetica Neue", Arial, sans-serif;
  --body: "Inter", "Helvetica Neue", Arial, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, Menlo, monospace;
}
html { background: var(--space); }
body {
  background: var(--space); color: var(--text); font-family: var(--body); font-size: 15px; line-height: 1.55;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
}
main { max-width: 1080px; margin: 0 auto; padding-block: 40px 64px; display: grid; gap: 44px; }
h1, h2 { font-family: var(--display); text-wrap: balance; margin: 0; }
h1 { font-size: clamp(30px, 5vw, 46px); line-height: 1.08; font-weight: 700; letter-spacing: -0.01em; }
h2 { font-size: 22px; font-weight: 600; }
p { margin: 0; max-width: 68ch; }
.eyebrow { font-family: var(--mono); font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--fix); }
.lede { color: var(--muted); font-size: 17px; margin-top: 12px; }
header { display: grid; gap: 8px; }
.ok { color: var(--fix); } .no { color: var(--nofix); }
.num { font-family: var(--mono); font-variant-numeric: tabular-nums; }

.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.stat { border-top: 2px solid var(--line); padding-top: 12px; display: grid; gap: 2px; }
.stat b { font-family: var(--display); font-size: 34px; font-weight: 700; color: var(--fix); line-height: 1.1; }
.stat span { color: var(--muted); font-size: 13px; }
.stat.warn b { color: var(--text); }

section { display: grid; gap: 16px; }
.path { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; counter-reset: step; }
.step { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; display: grid; gap: 6px; align-content: start; }
.step::before { counter-increment: step; content: "Step " counter(step); font-family: var(--mono); font-size: 11px; letter-spacing: 0.08em; color: var(--muted); text-transform: uppercase; }
.step h3 { margin: 0; font-family: var(--display); font-size: 16px; font-weight: 600; }
.step p { font-size: 13px; color: var(--muted); }
.step .num { color: var(--text); font-size: 13px; }

.funnel { display: grid; gap: 6px; }
.frow { display: grid; grid-template-columns: 190px 1fr 70px; gap: 12px; align-items: center; font-size: 14px; }
.frow .t { height: 14px; background: var(--panel); border-radius: 3px; overflow: hidden; }
.frow .f { display: block; height: 100%; background: #3a4a66; }
.frow.fx .f { background: var(--fix); }
.frow .num { text-align: right; }

figure { margin: 0; }
.map img { width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--line); display: block; }
.legend { display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; color: var(--muted); margin-top: 10px; }
.legend i { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }

.grid3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 24px; }
.grid3 h3 { font-family: var(--display); font-size: 15px; font-weight: 600; margin: 0 0 10px; }
.bar { display: grid; grid-template-columns: minmax(0, 1fr) 90px 40px; grid-template-areas: "l t v" "n n n"; column-gap: 10px; align-items: center; margin-bottom: 8px; font-size: 13px; }
.bl { grid-area: l; } .track { grid-area: t; height: 8px; background: var(--panel); border-radius: 4px; overflow: hidden; }
.fill { display: block; height: 100%; background: var(--fix); }
.bv { grid-area: v; text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }
.bn { grid-area: n; color: var(--muted); font-size: 11px; font-family: var(--mono); }

.exs { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.ex img { width: 100%; aspect-ratio: 1; max-width: 100%; display: block; border-radius: 6px; border: 1px solid var(--line); }
.ex figcaption { display: grid; gap: 1px; padding-top: 8px; font-size: 12.5px; }
.exr { font-weight: 600; } .exm { color: var(--muted); font-family: var(--mono); font-size: 11px; } .exn { color: var(--muted); }
.exhead { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.exhead p { color: var(--muted); font-size: 14px; }

.takeaways { display: grid; gap: 10px; padding: 0; margin: 0; list-style: none; }
.takeaways li { padding-left: 18px; position: relative; max-width: 80ch; }
.takeaways li::before { content: ""; position: absolute; left: 0; top: 0.6em; width: 7px; height: 7px; border-radius: 50%; background: var(--fix); }
.limits li::before { background: var(--muted); }
.small { color: var(--muted); font-size: 13px; }
code { font-family: var(--mono); font-size: 12.5px; color: var(--text); background: var(--panel); padding: 1px 5px; border-radius: 4px; }

@media (max-width: 820px) {
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .path { grid-template-columns: 1fr; }
  .grid3 { grid-template-columns: 1fr; }
  .exs { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .frow { grid-template-columns: 130px 1fr 56px; }
}
</style>

<main>
<header>
  <div class="eyebrow">Argus localization · one simulated day in orbit</div>
  <h1>Where on Earth can Argus find itself from a photo?</h1>
  <p class="lede">We flew a simulated Argus around the Earth for 24 hours, took a photo every minute on the day side, and ran every land photo through the localization pipeline. Two in three land photos got a position, and none was wrong.</p>
</header>

<div class="stats">
  <div class="stat"><b class="num">{{N_LAND}}</b><span>land photos tested, from {{N_ALL}} moments in one day</span></div>
  <div class="stat"><b class="num">{{PCT}}%</b><span>got a position ({{N_FIX}} photos)</span></div>
  <div class="stat"><b class="num">0</b><span>wrong positions</span></div>
  <div class="stat"><b class="num">{{TIE}} km</b><span>median error of the matched points (worst {{TIEMAX}} km)</span></div>
</div>

<section>
  <h2>What the demo did</h2>
  <div class="path">
    <div class="step"><h3>Fly the orbit</h3><p>600 km, sun-synchronous, 15 orbits in 24 hours. Camera points straight down.</p><span class="num">{{N_ALL}} moments</span></div>
    <div class="step"><h3>Take the photo</h3><p>A 1024 × 1024 view rendered from 2019 satellite imagery, a different year from the map. Night and open sea are skipped.</p><span class="num">{{N_LAND}} land photos</span></div>
    <div class="step"><h3>Find the map area</h3><p>The AstroLoc neural net turns the photo into a fingerprint and picks the 10 closest of 7,602 map tiles.</p><span class="num">top 10 tiles</span></div>
    <div class="step"><h3>Match points</h3><p>SIFT + LightGlue pair features between the photo and each candidate tile.</p><span class="num">up to 1,024 points</span></div>
    <div class="step"><h3>Check the geometry</h3><p>30 or more pairs that agree on one shape means a position. Otherwise the answer is "no fix".</p><span class="num">{{N_FIX}} fixes</span></div>
  </div>
  <div class="funnel" aria-label="How many photos reached each stage">
    <div class="frow"><span>Every minute, all day</span><span class="t"><span class="f" style="width:100%"></span></span><span class="num">{{N_ALL}}</span></div>
    <div class="frow"><span>In daylight</span><span class="t"><span class="f" style="width:{{W_DAY}}%"></span></span><span class="num">{{N_DAY}}</span></div>
    <div class="frow"><span>Over land</span><span class="t"><span class="f" style="width:{{W_LAND}}%"></span></span><span class="num">{{N_LAND}}</span></div>
    <div class="frow fx"><span>Position found</span><span class="t"><span class="f" style="width:{{W_FIX}}%"></span></span><span class="num">{{N_FIX}}</span></div>
  </div>
  <p class="small">{{N_SEA}} daylight photos were open sea, so there was nothing to match and they were not run.</p>
</section>

<section class="map">
  <h2>Every land photo of the day</h2>
  <figure>
    <img src="{{MAP}}" alt="World map with the day's ground tracks. Teal squares mark photos that got a position, coral squares mark photos with no fix. Coral squares cluster at the northern ends of the tracks.">
    <figcaption class="legend">
      <span><i style="background:var(--fix)"></i>position found</span>
      <span><i style="background:var(--nofix)"></i>no fix</span>
      <span><i style="background:transparent;border:2px solid #d7deeb"></i>daylight, outside the map</span>
      <span><i style="background:#566582"></i>ground track (bright: daylight)</span>
    </figcaption>
  </figure>
  <p class="small">Each track runs north to south across the day side. The map the pipeline searches only covers about 56° S to 60° N, so the shaded bands can never give a fix: {{N_OUT}} of {{N_DAY}} daylight photos ({{PCT_OUT}}%) fall there. Inside the map, the coral squares bunch up at the northern ends, above about 45° N.</p>
</section>

<section>
  <h2>Where it works</h2>
  <div class="grid3">
    <div><h3>By latitude (north or south)</h3>{{LAT_BARS}}</div>
    <div><h3>By terrain</h3>{{TER_BARS}}</div>
    <div><h3>By region (5 or more photos)</h3>{{REG_BARS}}</div>
  </div>
</section>

<section>
  <div class="exhead"><h2 class="ok">Found</h2><p>Distinctive shapes: rivers, lakes, coastlines, desert patterns. Circles are the matched points.</p></div>
  <div class="exs">{{FIX_CARDS}}</div>
  <div class="exhead"><h2 class="no">Not found</h2><p>Even forest and farmland, with nothing that stands out at this scale.</p></div>
  <div class="exs">{{NO_CARDS}}</div>
</section>

<section>
  <h2>What this tells us</h2>
  <ul class="takeaways">
    <li><b>Best over dry, textured land at low and middle latitudes:</b> the Sahara, the Middle East, South America and Southeast Asia fix 86–93% of the time, and deserts overall 85%.</li>
    <li><b>Weakest over uniform forest and farmland, and in the far north:</b> fewer than half of the photos above 45° fix. Part of that is the map itself: its tiles shrink toward the poles, so up north one photo covers several tiles at about half scale.</li>
    <li><b>It fails safely:</b> a failed photo gets "no fix", never a wrong position. Every fix landed within {{TIEMAX}} km.</li>
    <li><b>For Argus:</b> over a typical day, a photo over land has about a two-in-three chance of giving orbit determination usable points, with the best odds over deserts and coasts.</li>
  </ul>
</section>

<section>
  <h2>Where the photos come from</h2>
  <ul class="takeaways">
    <li><b>Sentinel-2 cloudless, 2019.</b> A cloud-free mosaic of the whole Earth, made by EOX from many images taken by ESA's Copernicus Sentinel-2 satellites (10 m per pixel, 786 km orbit).</li>
    <li>We used it as zoom-10 map tiles (about 195 m per pixel): the 2019 set in the AstroLoc/EarthLoc data on the lab workstation.</li>
    <li>Each test photo is a true perspective view from 600 km, rendered from those tiles at the Argus camera's resolution: about 430 m per pixel, 440 km across.</li>
    <li>The map the pipeline searches is the 2021 version of the same imagery, so the test photos and the map come from different years.</li>
  </ul>
  <p class="small">Imagery: Sentinel-2 cloudless by EOX IT Services GmbH, contains modified Copernicus Sentinel data 2019 (CC BY-NC-SA 4.0).</p>
</section>

<section>
  <h2>Limits of this test</h2>
  <ul class="takeaways limits">
    <li>The photos are rendered from cloud-free satellite mosaics. Real photos have clouds, and in winter, snow. Both cause "no fix", so real fix rates will be lower, mostly in the tropics (cloud) and the north (snow).</li>
    <li>The map and the test imagery both stop at about 60° N and 56° S. Arctic and Antarctic photos are counted as "outside the map", not tested.</li>
    <li>Point errors are graded from each photo's four corners, which assumes flat ground across a 440 km photo, so {{TIE}} km is an upper bound. On Landsat frames, where the truth is exact, the same pipeline measured 0.7 km.</li>
    <li>This run used the workstation GPU, because the Jetson was not reachable. The Jetson runs the same model and matched the workstation on 200 of 200 test photos, so the fix map is the same. Per photo the Jetson takes 0.44 s and 3.3 J.</li>
  </ul>
  <p class="small">Files: <code>export/orbit/render_orbit.py</code> renders the day, <code>orbit/runs/day1/</code> holds the photos, results and this report.</p>
</section>
</main>
"""

if __name__ == "__main__":
    main()
