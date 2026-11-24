"""Time FSW-Payload's Python OD on a pass that simulate_pass.py already wrote.

Runs only the OD solve (same call and settings as simulate_pass.py) on a run folder's
landmark_measurements.csv + imu_data.csv, and scores it against truth.csv. Use it to
measure OD on the Jetson: copy the run folder and FSW-Payload's python_od there.

    python3 time_od.py RUN_DIR --python-od PATH/TO/python_od [--repeat 3]

Run tegrastats alongside for power.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

J2000_EPOCH_UNIX_S = 946727936.0   # same constant as FSW-Payload python_od/data_loader.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--python-od", required=True, help="FSW-Payload's python_od folder")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()

    t0 = time.perf_counter()
    sys.path.insert(0, os.path.abspath(args.python_od))
    from data_loader import load_imu_csv, load_landmark_csv
    from optimizer import build_and_solve_with_outlier_rejection
    from residuals import IntegratorType
    import_s = time.perf_counter() - t0

    truth = np.loadtxt(os.path.join(args.run_dir, "truth.csv"), delimiter=",", skiprows=1)
    ts, R_true, V_true = truth[:, 0], truth[:, 1:4], truth[:, 4:7]

    runs = []
    for i in range(args.repeat):
        t1 = time.perf_counter()
        lm, starts, unc = load_landmark_csv(os.path.join(args.run_dir, "landmark_measurements.csv"))
        gy = load_imu_csv(os.path.join(args.run_dir, "imu_data.csv"))
        t2 = time.perf_counter()
        res = build_and_solve_with_outlier_rejection(
            lm, starts, gy, landmark_uncertainties=unc, integrator_type=IntegratorType.RK4,
            use_j2=True, use_drag=False, compute_covariance=False, mahal_threshold=5.0,
            max_iterations=10, landmark_huber_M=3.0)
        t3 = time.perf_counter()

        t_est = np.asarray(res["state_timestamps"]) + J2000_EPOCH_UNIX_S
        idx = np.searchsorted(ts, t_est - 1e-6)
        pos_err = np.linalg.norm(np.asarray(res["positions"]) - R_true[idx], axis=1)
        vel_err = np.linalg.norm(np.asarray(res["velocities"]) - V_true[idx], axis=1) * 1000
        runs.append({"load_s": t2 - t1, "solve_s": t3 - t2,
                     "pos_err_km_median": float(np.median(pos_err)),
                     "vel_err_m_s_median": float(np.median(vel_err)),
                     "measurements": len(lm), "states": len(t_est)})
        print(f"run {i + 1}: solve {t3 - t2:.1f} s (load {t2 - t1:.2f} s), "
              f"OD error {np.median(pos_err):.2f} km, {np.median(vel_err):.1f} m/s", flush=True)

    out = {"import_s": import_s, "runs": runs,
           "solve_s_median": float(np.median([r["solve_s"] for r in runs]))}
    with open(os.path.join(args.run_dir, "od_timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"solve time median {out['solve_s_median']:.1f} s over {len(runs)} run(s) -> od_timing.json")


if __name__ == "__main__":
    main()
