#!/usr/bin/env python3
"""
Model-in-the-loop OD dataset: the landmark bearings come from actually
running faithful_lora_v2 (DINOv2-B + SALAD, LoRA, the larger model that now
fits on the Jetson) through retrieve -> SIFT+LightGlue -> georeference on
rendered Argus frames, instead of od/make_dataset.py's bootstrapped error
statistics. Output is the same flight-format folder (landmark_measurements.csv,
imu_data.csv, truth.csv, dataset_meta.json), so od/ipopt_od.py runs on it
unchanged.

Per pass:
  1. Orbit (two-body + J2, same as od/make_dataset.py) placed so the
     mid-pass sub-satellite point is the centre of one Landsat-8 MGRS zone
     under /mnt/sda2/geotiffs (ascending pass). Nadir attitude, GNC-Payload
     gyro model, all reused from od/make_dataset.py.
  2. Each frame is RENDERED from that zone's GeoTIFFs: a nadir pinhole camera
     (body z boresight, GNC-Payload config.yaml fov_h = 66 deg, square pixels,
     image x = body +y, image y = body -x) is ray-cast onto a spherical Earth
     (R_EARTH, same sphere the landmarks are placed on), and the hit points
     are sampled from a per-zone mosaic of the 500 GeoTIFFs (cached under
     output/od_mosaics/).
  3. The frame goes through the real pipeline against the global zoom 8-10
     reference DB that astroloc/eval/evaluate_argus_geotiffs.py built for
     faithful_lora_v2 (39,596 tiles, no position prior). Retrieval uses the
     centre square crop (R@1 71% vs 55% for the squashed full frame on those
     GeoTIFFs); matching uses the full frame.
  4. Every inlier tie point (u, v, lat, lon) becomes one landmark row: body
     bearing = the camera ray through (u, v); landmark ECI = (lat, lon, h=0)
     on the sphere, rotated ECEF -> ECI by the Earth rotation angle at the
     frame time. The truth's own frame (ERA-only rotation, no precession/
     nutation/polar motion) is used for both rendering and landmarks, so the
     only error in a landmark is the model's.
  5. sigma: --sigma svr (default) is the per-frame SVR prediction from
     num_inliers/similarity, like --noise svr in make_dataset.py; --sigma
     constant uses --sigma-km at the nadir range.

Diagnostics that the flight format has no room for -- each tie point's true
ground error, each frame's retrieval/match outcome -- go to
landmark_truth_errors.csv and dataset_meta.json, and each rendered frame is
saved under frames/.

Cross-sensor caveat: the rendered frames are Landsat-8 composites and the DB
is Sentinel-2 cloudless; the model never saw Landsat in training.

Usage (from the repository root, pri_env, needs a GPU):
    python -m od.make_dataset_model output/od_datasets/model_11R --zone 11R
    python -m od.ipopt_od output/od_datasets/model_11R
"""
import argparse
import csv
import glob
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_HOME", "/mnt/sdc1/astroloc/reference_db/astroloc_train/cache/torch")

import numpy as np
import yaml
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import map_coordinates

from od.data_loader import write_imu_csv, write_landmark_csv
from od.make_dataset import (
    EPOCH_UNIX_MS,
    GYRO_BIAS_STD,
    GYRO_BIAS_TAU,
    GYRO_NOISE_DENSITY,
    nadir_attitude,
    propagate,
    propagate_truth,
    simulate_gyro,
)
from od.residuals import GM_EARTH, R_EARTH

GEOTIFF_ROOT = "/mnt/sda2/geotiffs"
MOSAIC_DIR = Path("output/od_mosaics")
ASTROLOC_ROOT = "/mnt/sdc1/astroloc/reference_db/astroloc_train"
MODEL_NAME = "faithful_lora_v2"
CHECKPOINT = f"{ASTROLOC_ROOT}/checkpoints_{MODEL_NAME}/final.pt"
GLOBAL_DB_DIR = f"/mnt/sdc1/astroloc/reference_db/argus_geotiff_eval/db/{MODEL_NAME}_2021_z08-09-10"
FOV_H_DEG = 66.0  # GNC-Payload config.yaml satellite.cameras[*].fov_h
# camera frame (x right, y down, z optical axis) -> body frame
BODY_R_CAMERA = np.array([[0.0, -1.0, 0.0],
                          [1.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0]])


# ── Earth rotation ────────────────────────────────────────────────────────────
def earth_rotation_angle(unix_s: np.ndarray | float) -> np.ndarray:
    """IAU 2000 Earth Rotation Angle [rad] (UT1 ~ UTC)."""
    d = np.asarray(unix_s, dtype=float) / 86400.0 + 2440587.5 - 2451545.0
    return 2.0 * np.pi * np.mod(0.7790572732640 + 1.00273781191135448 * d, 1.0)


def rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def latlon_to_ecef_km(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return R_EARTH * np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def ecef_to_latlon_deg(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.linalg.norm(p, axis=-1)
    return np.degrees(np.arcsin(p[..., 2] / r)), np.degrees(np.arctan2(p[..., 1], p[..., 0]))


def great_circle_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    a, b = latlon_to_ecef_km(lat1, lon1), latlon_to_ecef_km(lat2, lon2)
    cosang = np.clip(np.sum(a * b, axis=-1) / R_EARTH**2, -1.0, 1.0)
    return R_EARTH * np.arccos(cosang)


# ── Orbit placement ───────────────────────────────────────────────────────────
def state_over_point(lat_deg: float, lon_deg: float, unix_s: float, altitude_km: float,
                     inclination_deg: float, descending: bool = False) -> np.ndarray:
    """Circular-orbit ECI state whose sub-satellite point is (lat, lon) at unix_s."""
    inc = np.radians(inclination_deg)
    s = np.sin(np.radians(lat_deg)) / np.sin(inc)
    if abs(s) > 1.0:
        raise ValueError(f"latitude {lat_deg} unreachable at inclination {inclination_deg}")
    u = np.arcsin(s)
    if descending:
        u = np.pi - u
    alpha = earth_rotation_angle(unix_s) + np.radians(lon_deg)  # right ascension of the point
    raan = alpha - np.arctan2(np.cos(inc) * np.sin(u), np.cos(u))
    a = R_EARTH + altitude_km
    v = np.sqrt(GM_EARTH / a)
    cO, sO, ci, si, cu, su = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc), np.cos(u), np.sin(u)
    r_hat = np.array([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si])
    v_hat = np.array([-cO * su - sO * cu * ci, -sO * su + cO * cu * ci, cu * si])
    return np.concatenate([a * r_hat, v * v_hat])


# ── Zone mosaic ───────────────────────────────────────────────────────────────
def load_zone_mosaic(zone: str, res_m: float) -> dict:
    """All of a zone's GeoTIFFs merged (first-file-wins, nodata 0) at res_m,
    cached as .npz. Returns {image (H,W,3) uint8, transform, crs}."""
    import rasterio
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.merge import merge

    MOSAIC_DIR.mkdir(parents=True, exist_ok=True)
    cache = MOSAIC_DIR / f"{zone}_{int(res_m)}m.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {"image": z["image"], "transform": Affine(*z["transform"]), "crs": str(z["crs"])}

    files = sorted(glob.glob(os.path.join(GEOTIFF_ROOT, zone, "*.tif")))
    if not files:
        raise FileNotFoundError(f"no GeoTIFFs for zone {zone} under {GEOTIFF_ROOT}")
    print(f"Building {zone} mosaic from {len(files)} GeoTIFFs at {res_m:.0f} m/px (one-off, cached) …")
    t0 = time.time()
    srcs = [rasterio.open(f) for f in files]
    try:
        arr, transform = merge(srcs, res=res_m, nodata=0, indexes=[1, 2, 3], resampling=Resampling.average)
        crs = srcs[0].crs.to_string()
    finally:
        for s in srcs:
            s.close()
    image = np.ascontiguousarray(arr.transpose(1, 2, 0)).astype(np.uint8)
    np.savez_compressed(cache, image=image, transform=np.array(transform)[:6], crs=crs)
    print(f"  {image.shape[1]}x{image.shape[0]} px in {time.time() - t0:.0f} s → {cache}")
    return {"image": image, "transform": transform, "crs": crs}


def mosaic_center_latlon(mosaic: dict) -> tuple[float, float]:
    """Centroid of the mosaic's valid (non-nodata) pixels."""
    valid = mosaic["image"].sum(axis=2) > 0
    rows, cols = np.nonzero(valid)
    x, y = mosaic["transform"] * (cols.mean() + 0.5, rows.mean() + 0.5)
    lon, lat = Transformer.from_crs(mosaic["crs"], "EPSG:4326", always_xy=True).transform(x, y)
    return float(lat), float(lon)


# ── Camera ────────────────────────────────────────────────────────────────────
class NadirCamera:
    def __init__(self, width: int, height: int, fov_h_deg: float = FOV_H_DEG):
        self.width, self.height = width, height
        self.f = (width / 2.0) / np.tan(np.radians(fov_h_deg) / 2.0)
        self.cx, self.cy = (width - 1) / 2.0, (height - 1) / 2.0

    def pixel_to_body(self, uv: np.ndarray) -> np.ndarray:
        d = np.stack([(uv[..., 0] - self.cx) / self.f, (uv[..., 1] - self.cy) / self.f,
                      np.ones(uv.shape[:-1])], axis=-1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return d @ BODY_R_CAMERA.T

    def pixel_grid(self) -> np.ndarray:
        u, v = np.meshgrid(np.arange(self.width, dtype=float), np.arange(self.height, dtype=float))
        return np.stack([u, v], axis=-1)


def ray_sphere_ecef(pos_ecef: np.ndarray, dirs_ecef: np.ndarray) -> np.ndarray:
    """First hit of rays from pos on the R_EARTH sphere (NaN where they miss)."""
    b = dirs_ecef @ pos_ecef
    c = pos_ecef @ pos_ecef - R_EARTH**2
    disc = b * b - c
    t = -b - np.sqrt(np.where(disc >= 0, disc, np.nan))
    return pos_ecef + t[..., None] * dirs_ecef


def ground_points_ecef(camera: NadirCamera, uv: np.ndarray, state: np.ndarray,
                       body_to_eci: np.ndarray, era: float) -> np.ndarray:
    eci_to_ecef = rot_z(-era)
    dirs = camera.pixel_to_body(uv) @ (eci_to_ecef @ body_to_eci).T
    return ray_sphere_ecef(eci_to_ecef @ state[:3], dirs)


def render_frame(camera: NadirCamera, mosaic: dict, state: np.ndarray,
                 body_to_eci: np.ndarray, era: float) -> np.ndarray:
    pts = ground_points_ecef(camera, camera.pixel_grid(), state, body_to_eci, era)
    lat, lon = ecef_to_latlon_deg(pts)
    x, y = Transformer.from_crs("EPSG:4326", mosaic["crs"], always_xy=True).transform(lon, lat)
    col, row = ~mosaic["transform"] * (x, y)
    coords = np.stack([row - 0.5, col - 0.5])
    out = np.zeros((camera.height, camera.width, 3), dtype=np.uint8)
    for ch in range(3):
        out[..., ch] = np.clip(map_coordinates(mosaic["image"][..., ch].astype(np.float32), coords,
                                               order=1, mode="constant", cval=0.0), 0, 255)
    return out


# ── Pipeline ──────────────────────────────────────────────────────────────────
def build_pipeline(device: str):
    from astroloc.models.dinov2_salad import DinoV2SaladRetriever
    from database.reference_database import ReferenceDatabase
    from georeference.georeferencer import Georeferencer
    from index.faiss_index import FaissFlatIndex
    from matchers.sift_lightglue_matcher import SiftLightGlueMatcher

    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    retriever = DinoV2SaladRetriever.from_checkpoint(CHECKPOINT, device=device)
    db = ReferenceDatabase.load(GLOBAL_DB_DIR, retriever, FaissFlatIndex(retriever.descriptor_dim))
    matcher = SiftLightGlueMatcher(
        max_num_keypoints=config["matcher"]["max_num_keypoints"],
        img_size=config["matcher"]["img_size"],
        max_ransac_iters=config["matcher"]["max_ransac_iters"],
        min_inliers=config["pipeline"]["min_inliers"],
        device=device,
    )
    return db, matcher, Georeferencer(), config["pipeline"]


def localize(frame: np.ndarray, db, matcher, georef, top_k: int, min_inliers: int) -> dict:
    """core/pipeline.LocalizationPipeline.localize, except retrieval embeds the
    centre square crop. Matcher exceptions on a candidate (see
    scripts/collect_error_dataset.py) skip that candidate."""
    h, w = frame.shape[:2]
    c0 = (w - h) // 2
    candidates = db.retrieve(frame[:, c0:c0 + h], top_k)
    best = None
    for rank, (tile, similarity) in enumerate(candidates):
        tile_image = np.array(Image.open(tile.image_path).convert("RGB"))
        try:
            m = matcher.match(frame, tile_image, tile_id=tile.tile_id)
        except Exception as e:  # noqa: BLE001
            print(f"    matcher failed on {tile.tile_id}: {type(e).__name__}: {e}")
            continue
        if best is None or m.num_inliers > best["match"].num_inliers:
            best = {"tile": tile, "match": m, "shape": tile_image.shape, "similarity": float(similarity), "rank": rank}
    if best is None or best["match"].num_inliers < min_inliers:
        return {"status": "no_fix", "num_inliers": 0 if best is None else best["match"].num_inliers,
                "tie_points": [], "tile_id": None if best is None else best["tile"].tile_id,
                "similarity": None if best is None else best["similarity"],
                "rank": None if best is None else best["rank"]}
    return {"status": "fix", "num_inliers": best["match"].num_inliers,
            "tie_points": georef.make_tie_points(best["match"], best["tile"], best["shape"]),
            "tile_id": best["tile"].tile_id, "similarity": best["similarity"], "rank": best["rank"]}


def main() -> None:
    p = argparse.ArgumentParser(description="Model-in-the-loop flight-format OD dataset (faithful_lora_v2)")
    p.add_argument("out_folder", type=Path)
    p.add_argument("--zone", default="11R", help="MGRS zone under /mnt/sda2/geotiffs to fly over")
    p.add_argument("--altitude-km", type=float, default=420.0)
    p.add_argument("--inclination-deg", type=float, default=51.6)
    p.add_argument("--descending", action="store_true")
    p.add_argument("--center-offset-km", type=lambda v: [float(x) for x in v.split(",")], default=[0.0, 0.0],
                   metavar="EAST,NORTH", help="shift the mid-pass sub-satellite point from the zone centre")
    p.add_argument("--frames", type=int, default=9)
    p.add_argument("--frame-dt", type=float, default=15.0)
    p.add_argument("--gyro-dt", type=float, default=1.0)
    p.add_argument("--image-width", type=int, default=1280)
    p.add_argument("--image-height", type=int, default=720)
    p.add_argument("--mosaic-res-m", type=float, default=400.0)
    p.add_argument("--max-landmarks-per-frame", type=int, default=0, help="random subsample; 0 = keep all inliers")
    p.add_argument("--sigma", choices=["svr", "constant"], default="svr")
    p.add_argument("--sigma-km", type=float, default=3.0, help="--sigma constant: ground error 1-sigma")
    p.add_argument("--top-k", type=int, default=None, help="default: config.yaml pipeline.top_k")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    stride = int(round(args.frame_dt / args.gyro_dt))
    if abs(stride * args.gyro_dt - args.frame_dt) > 1e-9:
        raise ValueError("--frame-dt must be a multiple of --gyro-dt")
    n_states = (args.frames - 1) * stride + 1
    rng = np.random.default_rng(args.seed)

    # ── Orbit, attitude, gyro ───────────────────────────────────────────────
    mosaic = load_zone_mosaic(args.zone, args.mosaic_res_m)
    lat0, lon0 = mosaic_center_latlon(mosaic)
    east_km, north_km = args.center_offset_km
    lat0 += np.degrees(north_km / R_EARTH)
    lon0 += np.degrees(east_km / (R_EARTH * np.cos(np.radians(lat0))))
    span_s = (n_states - 1) * args.gyro_dt
    t0_s = EPOCH_UNIX_MS / 1000.0
    x_mid = state_over_point(lat0, lon0, t0_s + span_s / 2, args.altitude_km, args.inclination_deg, args.descending)
    states = propagate_truth(n_states, args.gyro_dt, x0=propagate(x_mid, -span_s / 2))
    attitude = nadir_attitude(states)
    gyro, bias = simulate_gyro(attitude, args.gyro_dt, rng)
    state_ms = EPOCH_UNIX_MS + np.round(np.arange(n_states) * args.gyro_dt * 1000).astype(np.int64)
    era = earth_rotation_angle(state_ms / 1000.0)
    print(f"Pass over zone {args.zone}: mid-pass sub-satellite point ({lat0:.2f}, {lon0:.2f}), "
          f"{args.frames} frames every {args.frame_dt:g} s, {args.altitude_km:g} km")

    # ── Frames through the model ────────────────────────────────────────────
    camera = NadirCamera(args.image_width, args.image_height)
    db, matcher, georef, pcfg = build_pipeline(args.device)
    top_k = args.top_k or pcfg["top_k"]
    svr_bundle = None
    if args.sigma == "svr":
        from integration.od_integration_test import load_svr_error_model, svr_sigma_rad
        svr_bundle = load_svr_error_model(MODEL_NAME)

    out = args.out_folder
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows, diag, frame_log = [], [], []
    for g, si in enumerate(range(0, n_states, stride)):
        body_to_eci = attitude[si].as_matrix()
        frame = render_frame(camera, mosaic, states[si], body_to_eci, era[si])
        Image.fromarray(frame).save(out / "frames" / f"frame_{g:02d}.png")
        nodata = float((frame.sum(axis=2) == 0).mean())

        t_frame = time.time()
        res = localize(frame, db, matcher, georef, top_k, pcfg["min_inliers"])
        entry = {"frame": g, "state_index": si, "timestamp_ms": int(state_ms[si]), "nodata_frac": nodata,
                 "status": res["status"], "num_inliers": res["num_inliers"], "matched_tile": res["tile_id"],
                 "retrieval_similarity": res["similarity"], "retrieval_rank": res["rank"],
                 "elapsed_s": time.time() - t_frame}
        tps = res["tie_points"]
        if tps:
            uv = np.array([[tp.u, tp.v] for tp in tps])
            lat = np.array([tp.lat for tp in tps])
            lon = np.array([tp.lon for tp in tps])
            if args.max_landmarks_per_frame and len(tps) > args.max_landmarks_per_frame:
                keep = rng.choice(len(tps), args.max_landmarks_per_frame, replace=False)
                uv, lat, lon = uv[keep], lat[keep], lon[keep]
            true_lat, true_lon = ecef_to_latlon_deg(
                ground_points_ecef(camera, uv, states[si], body_to_eci, era[si]))
            err_km = great_circle_km(lat, lon, true_lat, true_lon)
            if args.sigma == "svr":
                sig = float(svr_sigma_rad(np.array([res["num_inliers"]]), np.array([res["similarity"]]),
                                          svr_bundle, args.altitude_km)[0])
            else:
                sig = float(np.arctan(args.sigma_km / args.altitude_km))
            bearing_body = camera.pixel_to_body(uv)
            landmark_eci = latlon_to_ecef_km(lat, lon) @ rot_z(era[si]).T
            for k in range(len(uv)):
                rows.append([state_ms[si], *bearing_body[k], *landmark_eci[k], g, sig])
                diag.append([g, int(state_ms[si]), *uv[k], lat[k], lon[k], true_lat[k], true_lon[k], err_km[k]])
            entry |= {"num_landmarks": len(uv), "sigma_rad": sig,
                      "median_landmark_error_km": float(np.median(err_km)),
                      "p90_landmark_error_km": float(np.percentile(err_km, 90))}
            print(f"  frame {g}: fix, {res['num_inliers']} inliers, rank {res['rank']}, "
                  f"median landmark error {entry['median_landmark_error_km']:.2f} km "
                  f"({entry['elapsed_s']:.1f} s)")
        else:
            print(f"  frame {g}: no fix ({res['num_inliers']} inliers, nodata {nodata:.0%})")
        frame_log.append(entry)

    if not rows:
        raise SystemExit("No frame produced a fix; nothing for OD to use.")

    # ── Write ───────────────────────────────────────────────────────────────
    write_landmark_csv(out / "landmark_measurements.csv", np.array(rows, dtype=float))
    write_imu_csv(out / "imu_data.csv", state_ms, gyro)
    quat = attitude.as_quat()
    with open(out / "truth.csv", "w") as f:
        f.write("timestamp_ms,pos_x_km,pos_y_km,pos_z_km,vel_x_kms,vel_y_kms,vel_z_kms,"
                "quat_x,quat_y,quat_z,quat_w,bias_x_rads,bias_y_rads,bias_z_rads\n")
        for t, s, q, b in zip(state_ms, states, quat, bias):
            f.write(f"{int(t)}," + ",".join(f"{v:.12g}" for v in np.concatenate([s, q, b])) + "\n")
    with open(out / "landmark_truth_errors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "timestamp_ms", "u", "v", "lat_est", "lon_est", "lat_true", "lon_true", "error_km"])
        w.writerows(diag)

    all_err = np.array([d[-1] for d in diag])
    meta = {
        "source": "model_in_the_loop",
        "model": MODEL_NAME,
        "checkpoint": CHECKPOINT,
        "reference_db": GLOBAL_DB_DIR,
        "zone": args.zone,
        "pass_center_latlon": [lat0, lon0],
        "altitude_km": args.altitude_km,
        "inclination_deg": args.inclination_deg,
        "descending": args.descending,
        "center_offset_km": args.center_offset_km,
        "frames": args.frames,
        "frame_dt_s": args.frame_dt,
        "gyro_dt_s": args.gyro_dt,
        "image_size": [args.image_width, args.image_height],
        "focal_px": camera.f,
        "mosaic_res_m": args.mosaic_res_m,
        "top_k": top_k,
        "sigma_mode": args.sigma,
        "seed": args.seed,
        "gyro_noise_rad_s": GYRO_NOISE_DENSITY,
        "gyro_bias_std_rad_s": GYRO_BIAS_STD,
        "gyro_bias_tau_s": GYRO_BIAS_TAU,
        "true_gyro_bias_mean_rad_s": bias.mean(axis=0).tolist(),
        "num_fixes": sum(e["status"] == "fix" for e in frame_log),
        "num_landmarks": len(rows),
        "landmark_error_km": {"median": float(np.median(all_err)), "p90": float(np.percentile(all_err, 90)),
                              "max": float(all_err.max())},
        "per_frame": frame_log,
    }
    with open(out / "dataset_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"Wrote {len(rows)} landmark rows from {meta['num_fixes']}/{args.frames} frames, "
          f"{n_states} gyro rows → {out}")
    print(f"Landmark ground error: median {meta['landmark_error_km']['median']:.2f} km, "
          f"p90 {meta['landmark_error_km']['p90']:.2f} km, max {meta['landmark_error_km']['max']:.1f} km")


if __name__ == "__main__":
    main()
