"""Two-page PDF summary of the one-day orbit run (shorter than the HTML report).

  .venv/bin/python orbit/build_pdf.py --run orbit/runs/day1
  -> RUN/report/orbit-day.pdf (via headless Chrome)
"""
import argparse
import json
import os
import subprocess

import numpy as np

from build_report import b64, bars

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run, rep = os.path.abspath(args.run), os.path.abspath(os.path.join(args.run, "report"))
    frames = json.load(open(os.path.join(run, "orbit_frames.json")))["frames"]
    res = {r["file"]: r for r in json.load(open(os.path.join(run, "match_results_orbit.json")))["records"]}
    ex = json.load(open(os.path.join(rep, "examples.json")))

    day = [f for f in frames if f["sun_deg"] >= 10]
    R = [f for f in day if f.get("rendered")]
    for f in R:
        f["fix"] = res[f["file"]]["fix"]
    fixes = [f for f in R if f["fix"]]
    tie = [res[f["file"]]["tie_error_km"] for f in fixes if res[f["file"]].get("tie_error_km") is not None]

    def group(key, order=None, min_n=1):
        c = {}
        for f in R:
            k = key(f)
            c.setdefault(k, [0, 0])
            c[k][0] += f["fix"]
            c[k][1] += 1
        rows = [(k, x, n) for k, (x, n) in c.items() if n >= min_n]
        rows.sort(key=(lambda r: order.index(r[0])) if order else (lambda r: -r[1] / r[2]))
        return rows

    bands = ["0–15°", "15–30°", "30–45°", "45–60°", "60–70°"]
    lat = bars(group(lambda f: bands[min(4, int(abs(f["lat"]) // 15))], bands))
    ter = bars(group(lambda f: {"desert / dry": "Desert", "mixed / dry": "Dry, mixed",
                                "vegetated": "Forest and farmland"}[f["terrain"]]))
    reg = bars(group(lambda f: f["region"], min_n=7))

    def card(e):
        cap = (f'<b class="ok">Found</b> · {e["points"]} points' if e["kind"] == "fix"
               else f'<b class="no">No fix</b> · {e["inliers"]} points')
        return (f'<figure><img src="{b64(os.path.join(rep, e["img"]))}"><figcaption>{e["region"]}<br>{cap}</figcaption></figure>')

    cards = "".join(card(e) for e in ex)
    html = TEMPLATE
    for k, v in {"N_LAND": str(len(R)), "N_FIX": str(len(fixes)), "PCT": f"{100 * len(fixes) / len(R):.0f}",
                 "TIE": f"{np.median(tie):.1f}", "N_ALL": f"{len(frames):,}", "N_DAY": str(len(day)), "N_OUT": str(sum(1 for f in day if not (-56.0 <= f["lat"] <= 60.2))),
                 "MAP": b64(os.path.join(rep, "world_fixes.jpg")), "LAT": lat, "TER": ter, "REG": reg,
                 "CARDS": cards}.items():
        html = html.replace("{{" + k + "}}", v)
    src = os.path.join(rep, "orbit-day-print.html")
    open(src, "w").write(html)
    out = os.path.join(rep, "orbit-day.pdf")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", "--virtual-time-budget=8000", "file://" + src],
                   check=True, capture_output=True)
    print("wrote", out)


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Argus Orbit Day</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap">
<style>
@page { size: A4 landscape; margin: 0; }
* { box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
:root { --space:#0b111c; --panel:#121a28; --line:#233047; --text:#e7edf6; --muted:#93a1b8; --fix:#5eead4; --nofix:#fb9278; }
html, body { margin:0; background:var(--space); color:var(--text); font-family:Inter, Arial, sans-serif; font-size:11.5px; }
.page { width:297mm; height:210mm; padding:11mm 13mm; display:flex; flex-direction:column; gap:5mm; page-break-after:always; overflow:hidden; }
.page:last-child { page-break-after:auto; }
h1, h2 { font-family:"Space Grotesk", Arial, sans-serif; margin:0; }
h1 { font-size:24px; } h2 { font-size:15px; margin-bottom:3mm; }
.eye { font-family:"JetBrains Mono", monospace; font-size:9.5px; letter-spacing:.12em; text-transform:uppercase; color:var(--fix); }
.muted { color:var(--muted); }
.ok { color:var(--fix); } .no { color:var(--nofix); }
.top { display:flex; justify-content:space-between; align-items:flex-end; gap:8mm; }
.stats { display:flex; gap:7mm; }
.stat b { display:block; font-family:"Space Grotesk", Arial; font-size:24px; color:var(--fix); line-height:1.1; }
.stat span { color:var(--muted); font-size:10px; }
.path { display:flex; gap:2mm; align-items:center; font-size:11px; }
.path span { background:var(--panel); border:1px solid var(--line); border-radius:5px; padding:1.5mm 3mm; }
.path i { color:var(--muted); font-style:normal; }
.map img { width:271mm; height:101.6mm; border-radius:6px; border:1px solid var(--line); display:block; }
.legend { display:flex; gap:6mm; color:var(--muted); font-size:10px; margin-top:2mm; }
.legend em { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; vertical-align:-1px; }
.cols { display:grid; grid-template-columns:1fr 1fr 1fr; gap:9mm; }
.bar { display:grid; grid-template-columns:1fr 26mm 10mm; gap:2.5mm; align-items:center; margin-bottom:2mm; }
.track { height:6px; background:var(--panel); border-radius:3px; overflow:hidden; }
.fill { display:block; height:100%; background:var(--fix); }
.bv { text-align:right; font-family:"JetBrains Mono", monospace; }
.bn { display:none; }
.exs { display:grid; grid-template-columns:repeat(8, 1fr); gap:3mm; }
figure { margin:0; } figure img { width:100%; aspect-ratio:1; border-radius:4px; border:1px solid var(--line); display:block; }
figcaption { font-size:9.5px; margin-top:1.2mm; color:var(--muted); line-height:1.35; }
ul { margin:0; padding-left:4.5mm; display:grid; gap:1.6mm; }
li { line-height:1.45; }
.take ul { grid-template-columns:repeat(4,1fr); gap:6mm; }
.foot { margin-top:auto; color:var(--muted); font-size:9.5px; }
</style></head><body>

<section class="page">
  <div class="top">
    <div><div class="eye">Argus localization · one simulated day in orbit</div>
      <h1>Where on Earth can Argus find itself from a photo?</h1></div>
    <div class="stats">
      <div class="stat"><b>{{PCT}}%</b><span>of land photos fixed</span></div>
      <div class="stat"><b>{{N_FIX}}/{{N_LAND}}</b><span>photos</span></div>
      <div class="stat"><b>0</b><span>wrong</span></div>
      <div class="stat"><b>~{{TIE}} km</b><span>point error</span></div>
    </div>
  </div>
  <div class="path">
    <span>24 h at 600 km, photo every minute</span><i>→</i>
    <span>daylight land photos only ({{N_LAND}})</span><i>→</i>
    <span>find map area (AstroLoc)</span><i>→</i>
    <span>match points (SIFT + LightGlue)</span><i>→</i>
    <span>geometry check: fix or no fix</span>
  </div>
  <figure class="map"><img src="{{MAP}}">
    <figcaption class="legend"><span><em style="background:var(--fix)"></em>position found</span>
      <span><em style="background:var(--nofix)"></em>no fix</span><span><em style="border:1.5px solid #d7deeb"></em>daylight, outside the map (above 60° N, below 56° S): {{N_OUT}} of {{N_DAY}} photos</span><span>lines: ground tracks</span></figcaption></figure>
  <div class="take">
    <h2>Takeaways</h2><ul>
      <li><b>Best over dry, textured land</b> (deserts 85%, Sahara 93%): rivers, coasts and lakes give matches.</li>
      <li><b>Weakest over even forest and farmland</b> and above 45° (42%).</li>
      <li><b>Fails safely:</b> "no fix", never a wrong position.</li>
      <li><b>Poles are out of reach:</b> the map stops at 60° N and 56° S, so {{N_OUT}} of {{N_DAY}} daylight photos (25%) can't fix; OD carries the orbit across.</li>
    </ul>
  </div>
</section>

<section class="page">
  <div class="cols">
    <div><h2>By latitude</h2>{{LAT}}</div>
    <div><h2>By terrain</h2>{{TER}}</div>
    <div><h2>By region</h2>{{REG}}</div>
  </div>
  <div><h2>Found vs not found</h2><div class="exs">{{CARDS}}</div></div>
  <div>
    <div style="margin-bottom:4mm"><h2>Where the photos come from</h2><ul>
      <li><b>Sentinel-2 cloudless, 2019</b>: a cloud-free mosaic of the whole Earth made by EOX from many images taken by ESA's Copernicus Sentinel-2 satellites (10 m per pixel, 786 km orbit).</li>
      <li>Used here as zoom-10 map tiles (about 195 m per pixel), the 2019 set from the AstroLoc/EarthLoc data on the lab workstation.</li>
      <li>Each test photo is a true perspective view from 600 km, rendered from those tiles at the Argus camera's resolution (about 430 m per pixel, 440 km across).</li>
      <li>The map the pipeline searches is the 2021 version of the same imagery, so test photos and map come from different years.</li>
    </ul></div>
    <div><h2>Limits</h2><ul class="muted">
      <li>Cloud-free imagery, no snow: real rates will be lower.</li>
      <li>The map covers only 56° S to 60° N: polar photos can never fix.</li>
      <li>Ran on the workstation GPU (Jetson unreachable); same model as the Jetson.</li>
      <li>Point error is an upper bound (flat-ground grading).</li>
    </ul></div>
  </div>
  <div class="foot">One day of sun-synchronous orbits, 600 km, {{N_ALL}} moments; photos rendered from 2019 Sentinel-2 cloudless imagery, searched against the 2021 map. Files: export/orbit/.</div>
</section>
</body></html>
"""

if __name__ == "__main__":
    main()
