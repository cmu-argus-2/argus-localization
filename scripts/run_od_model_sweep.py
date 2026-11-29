#!/usr/bin/env python3
"""Sweep od/make_dataset_model.py + od/ipopt_od.py over every Landsat-8 zone
and several pass geometries, and tabulate the OD error.

Each pass's dataset is made once (svr sigma, as written by the generator).
A copy with the sigma column replaced by a constant (--const-sigma-km at the
altitude) is solved too, since the sigma doesn't change the model output.

Usage (repo root, pri_env, GPU):
    python scripts/run_od_model_sweep.py
Results: output/od_sweep/summary.csv (+ per-pass logs under output/od_sweep/logs)
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

GEOTIFF_ROOT = Path("/mnt/sda2/geotiffs")
PASSES = {
    "asc": [],
    "desc": ["--descending"],
    "asc_e150": ["--center-offset-km", "150,0"],
}


def run(cmd: list[str], log: Path) -> int:
    with open(log, "w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def latest_result(name: str) -> dict | None:
    dirs = sorted(Path("output/od_results", name).glob("*/od_result.json"))
    if not dirs:
        return None
    return json.load(open(dirs[-1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zones", nargs="+", default=sorted(p.name for p in GEOTIFF_ROOT.iterdir() if p.is_dir()))
    ap.add_argument("--passes", nargs="+", default=list(PASSES), choices=list(PASSES))
    ap.add_argument("--const-sigma-km", type=float, default=1.0)
    ap.add_argument("--altitude-km", type=float, default=420.0)
    ap.add_argument("--out", type=Path, default=Path("output/od_sweep"))
    args = ap.parse_args()

    py = sys.executable
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "summary.csv"
    fields = ["zone", "pass", "sigma", "frames_fixed", "num_landmarks", "landmark_median_km", "landmark_p90_km",
              "landmark_max_km", "status", "rms_pos_km", "max_pos_km", "rms_vel_ms", "rms_att_deg", "rejected"]
    done = set()
    if summary_path.exists():
        done = {(r["zone"], r["pass"], r["sigma"]) for r in csv.DictReader(open(summary_path))}
    new_file = not summary_path.exists()
    sf = open(summary_path, "a", newline="")
    w = csv.DictWriter(sf, fieldnames=fields)
    if new_file:
        w.writeheader()

    for zone in args.zones:
        for pname in args.passes:
            if (zone, pname, "svr") in done and (zone, pname, "const") in done:
                continue
            name = f"model_{zone}_{pname}"
            ds = Path("output/od_datasets") / name
            print(f"[{zone}/{pname}] generating …", flush=True)
            rc = run([py, "-u", "-m", "od.make_dataset_model", str(ds), "--zone", zone,
                      "--altitude-km", str(args.altitude_km), *PASSES[pname]], logs / f"{name}_gen.log")
            meta_path = ds / "dataset_meta.json"
            if rc != 0 or not meta_path.exists() or not (ds / "landmark_measurements.csv").exists():
                print(f"[{zone}/{pname}] no usable fixes (rc={rc})", flush=True)
                for sig in ("svr", "const"):
                    w.writerow({"zone": zone, "pass": pname, "sigma": sig, "frames_fixed": 0, "status": "no_fixes"})
                sf.flush()
                continue
            meta = json.load(open(meta_path))

            const_ds = Path("output/od_datasets") / f"{name}_const"
            if const_ds.exists():
                shutil.rmtree(const_ds)
            shutil.copytree(ds, const_ds, ignore=shutil.ignore_patterns("frames"))
            sig_rad = float(np.arctan(args.const_sigma_km / args.altitude_km))
            lm = const_ds / "landmark_measurements.csv"
            lines = lm.read_text().splitlines()
            lines = [lines[0]] + [",".join(l.split(",")[:8] + [repr(sig_rad)]) for l in lines[1:] if l.strip()]
            lm.write_text("\n".join(lines) + "\n")

            for sig, d in (("svr", ds), ("const", const_ds)):
                rc = run([py, "-m", "od.ipopt_od", str(d), "--ipopt-print-level", "0"], logs / f"{d.name}_od.log")
                res = latest_result(d.name)
                row = {"zone": zone, "pass": pname, "sigma": sig, "frames_fixed": meta["num_fixes"],
                       "num_landmarks": meta["num_landmarks"],
                       "landmark_median_km": meta["landmark_error_km"]["median"],
                       "landmark_p90_km": meta["landmark_error_km"]["p90"],
                       "landmark_max_km": meta["landmark_error_km"]["max"]}
                odlog = (logs / f"{d.name}_od.log").read_text()
                rej = [l for l in odlog.splitlines() if "rejected=" in l]
                row["rejected"] = rej[-1].split("rejected=")[1].split()[0] if rej else ""
                te = (res or {}).get("truth_errors")
                if rc != 0 or te is None:
                    row["status"] = f"od_failed_rc{rc}"
                else:
                    row |= {"status": "ok", "rms_pos_km": te["rms_position_error_km"],
                            "max_pos_km": te["max_position_error_km"], "rms_vel_ms": te["rms_velocity_error_ms"],
                            "rms_att_deg": te["rms_attitude_error_deg"]}
                w.writerow(row)
                sf.flush()
                print(f"[{zone}/{pname}/{sig}] {row['status']} fixes={meta['num_fixes']} "
                      f"lm_med={meta['landmark_error_km']['median']:.2f}km "
                      f"pos={row.get('rms_pos_km', float('nan')):.2f}km vel={row.get('rms_vel_ms', float('nan')):.1f}m/s",
                      flush=True)
    sf.close()
    print("SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
