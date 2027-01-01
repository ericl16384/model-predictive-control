"""
Shared backend-agnostic visualization core for Stage 8 dashboards (`visualize.py`
and `visualize_web.py`).

Centralizes all non-rendering logic so the Matplotlib (`visualize.py` +
`viz_components.py`) and localhost HTML5 Canvas (`visualize_web.py`) frontends
remain thin display backends:
- Shared constants, color/identity resolution, geometry & segmentation helpers
- Source metadata/array adapters and `OccupancyGridReplayer`
- `PlaybackState` and `VizSession` (single-car & multi-car session management)
- Overlay & car-frame extraction (`extract_map_overlays`, `extract_car_frame`)
- Telemetry & Kamm's circle data preparation (`prepare_single_telemetry`,
  `prepare_compare_telemetry`, `prepare_kamm_frame`)
- HUD formatting (`format_waiting_hud`, `format_single_hud`, `format_comparison_hud`)
- CLI argument parser, visual config builder, session launcher, and summary printers
"""

from __future__ import annotations

import argparse
import colorsys
from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from config import (
    DEFAULT_CAR_COLORS,
    CarConfig,
    SimConfig,
    VisualConfig,
    WorldConfig,
    make_comparison_cars,
    parse_car_spec,
)
from save_load import LiveSimBuffer, load_checkpoint
from sim import get_car_circles, start_live_simulation, start_multi_live_simulation
from world import OccupancyGrid, eval_uniform_cubic_bspline_2d, track_wall_points

FAILSAFE_LABELS = {0: "NOMINAL", 1: "SHIFTED", 2: "FAILSAFE_BRAKE"}
KAMM_TRAIL_STEPS = 25

SFC_FACE_COLOR = (0.09, 0.75, 0.81, 0.06)
SFC_EDGE_COLOR = (0.05, 0.55, 0.65, 0.35)
SFC_TAIL_FACE_COLOR = (0.61, 0.35, 0.71, 0.04)
SFC_TAIL_EDGE_COLOR = (0.61, 0.35, 0.71, 0.24)


def _parse_rgb(color: str) -> tuple[float, float, float]:
    """Parses `#rrggbb`, `#rgb`, or named CSS/Matplotlib colors to `(r, g, b)` in `[0, 1]`."""
    s = color.strip()
    if s.startswith("#"):
        hex_part = s[1:]
        if len(hex_part) == 3:
            r, g, b = (int(ch * 2, 16) for ch in hex_part)
            return r / 255.0, g / 255.0, b / 255.0
        if len(hex_part) in (6, 8):
            r = int(hex_part[0:2], 16)
            g = int(hex_part[2:4], 16)
            b = int(hex_part[4:6], 16)
            return r / 255.0, g / 255.0, b / 255.0
    try:
        from PIL import ImageColor

        r, g, b = ImageColor.getrgb(s)[:3]
        return r / 255.0, g / 255.0, b / 255.0
    except Exception:
        from matplotlib.colors import to_rgb

        r, g, b = to_rgb(s)
        return float(r), float(g), float(b)


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    r = max(0, min(255, int(round(rgb[0] * 255.0))))
    g = max(0, min(255, int(round(rgb[1] * 255.0))))
    b = max(0, min(255, int(round(rgb[2] * 255.0))))
    return f"#{r:02x}{g:02x}{b:02x}"


def car_hue_shades(hex_color: str) -> dict[str, str]:
    """Derives car-matched colors: trail, body, and horizon share the exact car color; tail and tint differ."""
    r, g, b = _parse_rgb(hex_color)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    body = _rgb_to_hex((r, g, b))
    tail = _rgb_to_hex(colorsys.hsv_to_rgb(h, max(s * 0.45, 0.28), min(max(v * 1.15, 0.82), 0.98)))
    tint = _rgb_to_hex(colorsys.hsv_to_rgb(h, min(s * 0.28, 0.26), 0.97))
    return {
        "trail": body,
        "body": body,
        "horizon": body,
        "tail": tail,
        "tint": tint,
    }


def resolve_car_identities(
    cfgs: list[SimConfig],
) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """Assigns unique colors, derived hue shades, and display labels across compared cars."""
    car_colors: list[str] = []
    used_colors: set[str] = set()
    for c_idx, c_cfg in enumerate(cfgs):
        col = c_cfg.car_color
        if col.lower() in used_colors:
            for cand in DEFAULT_CAR_COLORS:
                if cand.lower() not in used_colors:
                    col = cand
                    break
            else:
                col = DEFAULT_CAR_COLORS[c_idx % len(DEFAULT_CAR_COLORS)]
        used_colors.add(col.lower())
        car_colors.append(col)
    shades_list = [car_hue_shades(col) for col in car_colors]

    car_names: list[str] = []
    seen_names: set[str] = set()
    for c_idx, c_cfg in enumerate(cfgs):
        base_name = c_cfg.car_name or f"Car {c_idx + 1}"
        name = base_name
        if name in seen_names:
            name = f"{base_name} #{c_idx + 1}"
        seen_names.add(name)
        car_names.append(name)
    return car_colors, shades_list, car_names


@dataclass
class SourceMeta:
    is_live: bool
    cfg: SimConfig
    track: dict
    periodic: bool
    track_length: float
    n_total: int
    time: np.ndarray
    init_pose: np.ndarray


def extract_source_meta(source: dict | LiveSimBuffer) -> SourceMeta:
    """Extracts immutable run metadata uniformly from either a live buffer or static dict."""
    is_live = isinstance(source, LiveSimBuffer)
    if is_live:
        return SourceMeta(
            is_live=True,
            cfg=source.cfg,
            track=source.track,
            periodic=source.periodic,
            track_length=source.track_length,
            n_total=source.n_steps,
            time=source.time,
            init_pose=source.states[0, :3],
        )
    return SourceMeta(
        is_live=False,
        cfg=source["cfg"],
        track=source["track"],
        periodic=source["periodic"],
        track_length=source["track_length"],
        n_total=len(source["time"]),
        time=source["time"],
        init_pose=source["states"][0, :3],
    )


def checkpoint_to_source_dict(ckpt: dict) -> dict:
    """Converts a `load_checkpoint()` dict into a standard playback results dict."""
    cfg: SimConfig = ckpt["cfg"]
    n = int(ckpt["n_completed"])
    logs = ckpt["logs"]
    out = {
        "cfg": cfg,
        "time": np.arange(n) * cfg.dt,
        "track": ckpt["track"],
        "track_length": float(ckpt["track_length"]),
        "periodic": bool(ckpt["periodic"]),
    }
    for name, arr in logs.items():
        out[name] = arr[: n + 1] if name == "states" else arr[:n]
    return out


def read_source_arrays(source: dict | LiveSimBuffer, cfg: SimConfig, n_total: int) -> dict:
    """Reads live or static simulation arrays cleanly behind a single interface."""
    if isinstance(source, LiveSimBuffer):
        n_ready, done, err = source.status()
        solve_ms = source.solve_times_ms
        return {
            "n_ready": n_ready,
            "done": done,
            "err": err,
            "states": source.states,
            "controls": source.controls,
            "v_theta": source.v_theta,
            "progress": source.progress,
            "ref_proj": source.ref_proj,
            "preds": source.predictions,
            "a_lat": source.a_lat,
            "solve_ms": solve_ms,
            "lidar_ms": getattr(source, "lidar_times_ms", np.zeros_like(solve_ms)),
            "grid_ms": getattr(source, "grid_times_ms", np.zeros_like(solve_ms)),
            "planner_ms": getattr(source, "planner_times_ms", np.zeros_like(solve_ms)),
            "other_ms": getattr(source, "other_times_ms", np.zeros_like(solve_ms)),
            "d_visible": source.d_visible,
            "min_clearance": source.min_clearance,
            "failsafe_mode": source.failsafe_mode,
            "lidar_origins": source.lidar_origins,
            "lidar_angles": source.lidar_angles,
            "lidar_ranges": source.lidar_ranges,
            "lidar_hits": source.lidar_hits,
            "mapped_free_area": source.mapped_free_area,
            "vcap_0": getattr(source, "vcap_0", np.full_like(solve_ms, cfg.max_speed)),
            "g_vis": getattr(source, "g_vis", np.zeros((len(solve_ms), 2))),
            "bspline_ctrl": getattr(source, "bspline_ctrl", None),
            "sfc_corners": getattr(source, "sfc_corners", None),
            "sfc_tail_corners": getattr(source, "sfc_tail_corners", None),
            "contingency_preds": getattr(source, "contingency_preds", None),
        }
    solve_ms = source["solve_times_ms"]
    return {
        "n_ready": n_total,
        "done": True,
        "err": None,
        "states": source["states"],
        "controls": source["controls"],
        "v_theta": source["v_theta"],
        "progress": source["progress"],
        "ref_proj": source["ref_proj"],
        "preds": source["predictions"],
        "a_lat": source["a_lat"],
        "solve_ms": solve_ms,
        "lidar_ms": source.get("lidar_times_ms", np.zeros_like(solve_ms)),
        "grid_ms": source.get("grid_times_ms", np.zeros_like(solve_ms)),
        "planner_ms": source.get("planner_times_ms", np.zeros_like(solve_ms)),
        "other_ms": source.get("other_times_ms", np.zeros_like(solve_ms)),
        "d_visible": source["d_visible"],
        "min_clearance": source["min_clearance"],
        "failsafe_mode": source["failsafe_mode"],
        "lidar_origins": source["lidar_origins"],
        "lidar_angles": source["lidar_angles"],
        "lidar_ranges": source["lidar_ranges"],
        "lidar_hits": source["lidar_hits"],
        "mapped_free_area": source["mapped_free_area"],
        "vcap_0": source.get("vcap_0", np.full_like(solve_ms, cfg.max_speed)),
        "g_vis": source.get("g_vis", np.zeros((len(solve_ms), 2))),
        "bspline_ctrl": source.get("bspline_ctrl", None),
        "sfc_corners": source.get("sfc_corners", None),
        "sfc_tail_corners": source.get("sfc_tail_corners", None),
        "contingency_preds": source.get("contingency_preds", None),
    }


def compute_map_bounds(
    tracks: list[dict],
    margin: float = 3.5,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Computes shared `(xlim, ylim)` framing all wall polylines across one or more tracks."""
    all_walls = np.vstack([track_wall_points(tr) for tr in tracks])
    xlim = (float(all_walls[:, 0].min() - margin), float(all_walls[:, 0].max() + margin))
    ylim = (float(all_walls[:, 1].min() - margin), float(all_walls[:, 1].max() + margin))
    return xlim, ylim


def compute_optimal_grid(
    n_items: int,
    avail_w: float,
    avail_h: float,
    track_w: float,
    track_h: float,
) -> tuple[int, int]:
    """Selects (nrows, ncols) maximizing equal-aspect viewing scale for English-reading-order tiles."""
    if n_items <= 1:
        return 1, 1
    tw = max(track_w, 1e-6)
    th = max(track_h, 1e-6)
    best_key = None
    best_grid = (1, n_items)
    for nrows in range(1, n_items + 1):
        ncols = math.ceil(n_items / nrows)
        cell_w = avail_w / ncols
        eff_h = max(0.5, (avail_h - 0.25 * (nrows - 1)) / nrows)
        scale = min(cell_w / tw, eff_h / th)
        empty = nrows * ncols - n_items
        key = (scale, -empty, ncols)
        if best_key is None or key > best_key:
            best_key = key
            best_grid = (nrows, ncols)
    return best_grid


def dedup_sfc_polygons(
    corners_frame: np.ndarray | None,
    exclude_keys: set | None = None,
    stride: int = 1,
) -> tuple[list[np.ndarray], set]:
    """
    Strips NaN padding and deduplicates SFC polygons within a single frame so shared
    spline-indexed polygons are drawn once without stacking alpha.
    """
    unique: list[np.ndarray] = []
    keys: set = set()
    if corners_frame is None or corners_frame.ndim != 3:
        return unique, keys
    excl = exclude_keys if exclude_keys is not None else set()
    for poly in corners_frame[::stride]:
        valid = np.all(np.isfinite(poly), axis=1)
        pts = poly[valid]
        if pts.shape[0] < 3 or np.allclose(pts, 0.0):
            continue
        key = tuple(np.round(pts, 3).ravel().tolist())
        if key in keys or key in excl:
            continue
        keys.add(key)
        unique.append(pts)
    return unique, keys


def car_polygon_points(
    x: float,
    y: float,
    psi: float,
    length: float = 3.2,
    width: float = 1.6,
) -> np.ndarray:
    corners_local = np.array([
        [-0.4, -width / 2],
        [length - 0.4, -width / 2],
        [length - 0.4, width / 2],
        [-0.4, width / 2],
    ])
    c, s = np.cos(psi), np.sin(psi)
    rot = np.array([[c, -s], [s, c]])
    return corners_local @ rot.T + np.array([x, y])


def build_masked_segments(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds NaN-separated line segments (x[i], y[i]) -> (x[i+1], y[i+1]) for True entries in `mask`."""
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return np.empty(0), np.empty(0)
    n = idx.size
    xs = np.full(3 * n, np.nan, dtype=np.float64)
    ys = np.full(3 * n, np.nan, dtype=np.float64)
    xs[0::3] = x[idx]
    xs[1::3] = x[idx + 1]
    ys[0::3] = y[idx]
    ys[1::3] = y[idx + 1]
    return xs, ys


def split_horizon_by_limit(
    X_pred: np.ndarray,
    cfg: SimConfig,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Splits the N predicted MPC segments into:
    - Red:    max friction + braking (a_long < 0)
    - Yellow: max friction + engine-driven acceleration (a_long > 0)
    - Orange: other
    """
    px = X_pred[0]
    py = X_pred[1]
    v = X_pred[3]
    delta = X_pred[4]

    a_long = (v[1:] - v[:-1]) / cfg.dt
    a_lat = (v[:-1] ** 2) * np.tan(delta[:-1]) / cfg.wheelbase
    a_tot = np.hypot(a_long, a_lat)
    a_fric = cfg.mu * cfg.g

    at_fric = a_tot >= 0.99 * a_fric
    is_fric_brake = at_fric & (a_long < 0.0)
    is_fric_accel = at_fric & (a_long > 0.0)
    is_other = (~is_fric_brake) & (~is_fric_accel)

    return (
        build_masked_segments(px, py, is_fric_brake),
        build_masked_segments(px, py, is_fric_accel),
        build_masked_segments(px, py, is_other),
    )


def split_accel_by_limit(
    ts: np.ndarray,
    a_long: np.ndarray,
    a_lat: np.ndarray,
    cfg: SimConfig,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Splits raw a_long(t) telemetry into the same Red / Yellow / Orange segments as the MPC horizon."""
    if ts.size < 2:
        empty = (np.empty(0), np.empty(0))
        return empty, empty, empty

    a_tot = np.hypot(a_long[:-1], a_lat[:-1])
    a_fric = cfg.mu * cfg.g

    at_fric = a_tot >= 0.99 * a_fric
    is_fric_brake = at_fric & (a_long[:-1] < 0.0)
    is_fric_accel = at_fric & (a_long[:-1] > 0.0)
    is_other = (~is_fric_brake) & (~is_fric_accel)

    return (
        build_masked_segments(ts, a_long, is_fric_brake),
        build_masked_segments(ts, a_long, is_fric_accel),
        build_masked_segments(ts, a_long, is_other),
    )


def compute_vis_grad_segments(
    data: dict,
    frame_i: int,
    start_i: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Builds NaN-separated active-perception visibility-gradient sticks in [start_i, frame_i]."""
    gvs_hist = data["g_vis"][start_i : frame_i + 1]
    gv_norms = np.hypot(gvs_hist[:, 0], gvs_hist[:, 1])
    gv_norm = float(gv_norms[-1])
    valid_rel = np.nonzero(gv_norms > 1e-3)[0]
    if valid_rel.size == 0:
        return np.empty(0), np.empty(0), gv_norm
    valid_abs = valid_rel + start_i
    n_v = valid_rel.size
    scales = np.minimum(6.0, 0.8 * gv_norms[valid_rel]) / gv_norms[valid_rel]
    vx0 = data["states"][valid_abs, 0]
    vy0 = data["states"][valid_abs, 1]
    vxs = np.full(3 * n_v, np.nan, dtype=np.float64)
    vys = np.full(3 * n_v, np.nan, dtype=np.float64)
    vxs[0::3] = vx0
    vxs[1::3] = vx0 + gvs_hist[valid_rel, 0] * scales
    vys[0::3] = vy0
    vys[1::3] = vy0 + gvs_hist[valid_rel, 1] * scales
    return vxs, vys, gv_norm


class OccupancyGridReplayer:
    """Incrementally replays LiDAR scans into a local OccupancyGrid synced to playback frames."""

    def __init__(self, cfg: SimConfig, track: dict, init_pose: np.ndarray):
        self.init_pose = init_pose
        self.grid = OccupancyGrid.from_track(cfg, track)
        self.grid.mark_footprint_free(*init_pose)
        self.frame = -1

    def sync(self, target_frame: int, data: dict) -> bool:
        if target_frame == self.frame:
            return False
        if target_frame < self.frame:
            self.grid.reset()
            self.grid.mark_footprint_free(*self.init_pose)
            self.frame = -1
        origins = data["lidar_origins"]
        angles = data["lidar_angles"]
        ranges = data["lidar_ranges"]
        hits = data["lidar_hits"]
        for idx in range(self.frame + 1, target_frame + 1):
            self.grid.update_from_polar(origins[idx], angles[idx], ranges[idx], hits[idx])
        self.frame = target_frame
        return True


# ---------------------------------------------------------------------------
# Overlay, Car-Frame, Telemetry & Kamm Data Preparation
# ---------------------------------------------------------------------------


@dataclass
class MapOverlayData:
    sfc_polys: list[np.ndarray]
    sfc_tail_polys: list[np.ndarray]
    bspline_x: np.ndarray
    bspline_y: np.ndarray
    vis_grad_x: np.ndarray
    vis_grad_y: np.ndarray
    gv_norm: float
    lidar_x: np.ndarray
    lidar_y: np.ndarray
    proj_x: tuple[float, float]
    proj_y: tuple[float, float]
    circles: list[tuple[float, float, float]]


def extract_map_overlays(
    data: dict,
    cfg: SimConfig,
    frame: int,
    u_bspline: np.ndarray,
    start_i: int = 0,
    show_circles: bool = False,
) -> MapOverlayData:
    """Extracts all world/perception map overlays for one frame as NumPy arrays."""
    sfc_stride = 1 if cfg.sfc_expansion_mode == "polygon_decomp" else 2
    hz_keys: set = set()
    sfc_corners = data["sfc_corners"]
    if sfc_corners is not None and sfc_corners.shape[0] > frame:
        hz_verts, hz_keys = dedup_sfc_polygons(sfc_corners[frame], stride=sfc_stride)
    else:
        hz_verts = []

    sfc_tail = data["sfc_tail_corners"]
    if sfc_tail is not None and sfc_tail.shape[0] > frame:
        tl_verts, _ = dedup_sfc_polygons(sfc_tail[frame], exclude_keys=hz_keys, stride=1)
    else:
        tl_verts = []

    bspline_x = np.empty(0, dtype=np.float64)
    bspline_y = np.empty(0, dtype=np.float64)
    bspline_ctrl = data["bspline_ctrl"]
    if bspline_ctrl is not None and bspline_ctrl.shape[0] > frame:
        ctrl_f = bspline_ctrl[frame].astype(np.float64)
        if np.any(ctrl_f != 0.0):
            pos_b, _, _ = eval_uniform_cubic_bspline_2d(ctrl_f, u_bspline)
            bspline_x = pos_b[0]
            bspline_y = pos_b[1]

    vxs, vys, gv_norm = compute_vis_grad_segments(data, frame, start_i=start_i)

    hit_mask = data["lidar_hits"][frame]
    if np.any(hit_mask):
        ox, oy = data["lidar_origins"][frame]
        ang_h = data["lidar_angles"][frame, hit_mask]
        rng_h = data["lidar_ranges"][frame, hit_mask]
        lidar_x = ox + rng_h * np.cos(ang_h)
        lidar_y = oy + rng_h * np.sin(ang_h)
    else:
        lidar_x = np.empty(0, dtype=np.float64)
        lidar_y = np.empty(0, dtype=np.float64)

    xf, yf, psif = data["states"][frame, :3]
    xrf, yrf = data["ref_proj"][frame]
    circles = (
        [(float(cx), float(cy), float(cfg.circle_radius)) for cx, cy in get_car_circles(xf, yf, psif, cfg)]
        if show_circles
        else []
    )
    return MapOverlayData(
        sfc_polys=hz_verts,
        sfc_tail_polys=tl_verts,
        bspline_x=bspline_x,
        bspline_y=bspline_y,
        vis_grad_x=vxs,
        vis_grad_y=vys,
        gv_norm=gv_norm,
        lidar_x=lidar_x,
        lidar_y=lidar_y,
        proj_x=(float(xf), float(xrf)),
        proj_y=(float(yf), float(yrf)),
        circles=circles,
    )


@dataclass
class CarFrameData:
    car_poly: np.ndarray
    trail_x: np.ndarray
    trail_y: np.ndarray
    fs_x: np.ndarray
    fs_y: np.ndarray
    hz_x: np.ndarray
    hz_y: np.ndarray
    use_hue: bool
    hz_brake: tuple[np.ndarray, np.ndarray]
    hz_accel: tuple[np.ndarray, np.ndarray]
    hz_other: tuple[np.ndarray, np.ndarray]
    tail_x: np.ndarray
    tail_y: np.ndarray


def extract_car_frame(
    data: dict,
    cfg: SimConfig,
    frame: int,
    start_i: int = 0,
    use_hue: bool = True,
    include_splits: bool = True,
) -> CarFrameData:
    """Extracts a car's pose polygon, trails, MPC horizon, and contingency tail for one frame."""
    xi, yi, psii = data["states"][frame, :3]
    car_poly = car_polygon_points(xi, yi, psii)
    trail_x = data["states"][start_i : frame + 1, 0]
    trail_y = data["states"][start_i : frame + 1, 1]

    if frame > start_i:
        fs_x, fs_y = build_masked_segments(
            trail_x,
            trail_y,
            data["failsafe_mode"][start_i:frame] == 2,
        )
    else:
        fs_x = np.empty(0, dtype=np.float64)
        fs_y = np.empty(0, dtype=np.float64)

    Xp = data["preds"][frame]
    hz_x = Xp[0, :]
    hz_y = Xp[1, :]
    empty_seg = (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
    if not use_hue and include_splits:
        hz_brake, hz_accel, hz_other = split_horizon_by_limit(Xp, cfg)
    else:
        hz_brake, hz_accel, hz_other = empty_seg, empty_seg, empty_seg

    cp_arr = data["contingency_preds"]
    if cp_arr is not None and cp_arr.shape[0] > frame and np.all(np.isfinite(cp_arr[frame, :2, :])):
        tail_x = cp_arr[frame, 0, :]
        tail_y = cp_arr[frame, 1, :]
    else:
        tail_x = np.empty(0, dtype=np.float64)
        tail_y = np.empty(0, dtype=np.float64)

    return CarFrameData(
        car_poly=car_poly,
        trail_x=trail_x,
        trail_y=trail_y,
        fs_x=fs_x,
        fs_y=fs_y,
        hz_x=hz_x,
        hz_y=hz_y,
        use_hue=bool(use_hue),
        hz_brake=hz_brake,
        hz_accel=hz_accel,
        hz_other=hz_other,
        tail_x=tail_x,
        tail_y=tail_y,
    )


@dataclass
class SingleTelemetryData:
    ts: np.ndarray
    v: np.ndarray
    v_theta: np.ndarray
    vcap_0: np.ndarray
    a_brake: tuple[np.ndarray, np.ndarray]
    a_accel: tuple[np.ndarray, np.ndarray]
    a_other: tuple[np.ndarray, np.ndarray]
    power: np.ndarray
    steer_deg: np.ndarray
    solve_ms: np.ndarray
    lidar_ms: np.ndarray
    grid_ms: np.ndarray
    planner_ms: np.ndarray
    other_ms: np.ndarray
    total_ms: np.ndarray
    peak_ms: float
    a_lat: np.ndarray
    a_long: np.ndarray


def prepare_single_telemetry(
    data: dict,
    t_all: np.ndarray,
    cfg: SimConfig,
    n_ready: int,
    *,
    include_kamm: bool = False,
) -> SingleTelemetryData | None:
    """Prepares all 4-panel telemetry arrays (and optional Kamm history) for single-car view."""
    if n_ready <= 0:
        return None
    ts = t_all[:n_ready]
    vs = data["states"][:n_ready, 3]
    a_long = data["controls"][:n_ready, 0]
    a_lat = data["a_lat"][:n_ready]
    a_brake, a_accel, a_other = split_accel_by_limit(ts, a_long, a_lat, cfg)
    power = np.minimum(cfg.max_accel, cfg.power_to_mass / (vs + 0.1))
    steer_deg = np.rad2deg(data["states"][:n_ready, 4])
    solve_ms = data["solve_ms"][:n_ready]
    lidar_ms = data["lidar_ms"][:n_ready]
    grid_ms = data["grid_ms"][:n_ready]
    planner_ms = data["planner_ms"][:n_ready]
    other_ms = data["other_ms"][:n_ready]
    total_ms = solve_ms + lidar_ms + grid_ms + planner_ms + other_ms
    peak_ms = float(np.max(total_ms))
    return SingleTelemetryData(
        ts=ts,
        v=vs,
        v_theta=data["v_theta"][:n_ready],
        vcap_0=data["vcap_0"][:n_ready],
        a_brake=a_brake,
        a_accel=a_accel,
        a_other=a_other,
        power=power,
        steer_deg=steer_deg,
        solve_ms=solve_ms,
        lidar_ms=lidar_ms,
        grid_ms=grid_ms,
        planner_ms=planner_ms,
        other_ms=other_ms,
        total_ms=total_ms,
        peak_ms=peak_ms,
        a_lat=a_lat if include_kamm else np.empty(0, dtype=np.float64),
        a_long=a_long if include_kamm else np.empty(0, dtype=np.float64),
    )


@dataclass
class CompareCarTelemetry:
    ts: np.ndarray
    v: np.ndarray
    a_long: np.ndarray
    steer_deg: np.ndarray
    solve_ms: np.ndarray


@dataclass
class CompareTelemetryData:
    focus: int
    series: list[CompareCarTelemetry]
    focus_ts: np.ndarray
    focus_v_theta: np.ndarray
    focus_power: np.ndarray
    peak_ms: float


def prepare_compare_telemetry(
    datas: list[dict],
    t_alls: list[np.ndarray],
    cfgs: list[SimConfig],
    readys: list[int],
    focus: int,
) -> CompareTelemetryData:
    """Prepares multi-car comparison telemetry series and focused-car auxiliary traces."""
    empty = np.empty(0, dtype=np.float64)
    series: list[CompareCarTelemetry] = []
    peak_ms = 0.0
    for i, nr in enumerate(readys):
        if nr <= 0:
            series.append(CompareCarTelemetry(ts=empty, v=empty, a_long=empty, steer_deg=empty, solve_ms=empty))
            continue
        d = datas[i]
        s_ms = d["solve_ms"][:nr]
        peak_ms = max(peak_ms, float(np.max(s_ms)))
        series.append(
            CompareCarTelemetry(
                ts=t_alls[i][:nr],
                v=d["states"][:nr, 3],
                a_long=d["controls"][:nr, 0],
                steer_deg=np.rad2deg(d["states"][:nr, 4]),
                solve_ms=s_ms,
            )
        )

    nr_f = readys[focus]
    if nr_f > 0:
        df = datas[focus]
        focus_ts = t_alls[focus][:nr_f]
        vs_f = df["states"][:nr_f, 3]
        focus_v_theta = df["v_theta"][:nr_f]
        focus_power = np.minimum(cfgs[focus].max_accel, cfgs[focus].power_to_mass / (vs_f + 0.1))
    else:
        focus_ts = empty
        focus_v_theta = empty
        focus_power = empty

    return CompareTelemetryData(
        focus=focus,
        series=series,
        focus_ts=focus_ts,
        focus_v_theta=focus_v_theta,
        focus_power=focus_power,
        peak_ms=peak_ms,
    )


@dataclass
class KammFrameData:
    trail_a_lat: np.ndarray
    trail_a_long: np.ndarray
    dot_a_lat: float
    dot_a_long: float


def prepare_kamm_frame(data: dict, frame: int) -> KammFrameData:
    """Extracts the trailing G-G window and current point for Kamm's Circle."""
    s_idx = max(0, frame - KAMM_TRAIL_STEPS)
    return KammFrameData(
        trail_a_lat=data["a_lat"][s_idx : frame + 1],
        trail_a_long=data["controls"][s_idx : frame + 1, 0],
        dot_a_lat=float(data["a_lat"][frame]),
        dot_a_long=float(data["controls"][frame, 0]),
    )


# ---------------------------------------------------------------------------
# HUD Formatting
# ---------------------------------------------------------------------------


def format_waiting_hud(errs: list[str | None], n_totals: list[int]) -> str:
    """Formats the initial generating/error HUD line before step 0 completes."""
    err_msgs = [e for e in errs if e is not None]
    if err_msgs:
        return f"ERROR: {err_msgs[0]}"
    return f"Generating step 0/{max(n_totals)}..."


def format_single_hud(
    data: dict,
    cfg: SimConfig,
    frame: int,
    t_now: float,
    track_len: float,
    periodic: bool,
    gv_norm: float,
    n_ready: int,
    n_total: int,
    done: bool,
    paused: bool,
) -> str:
    """Formats the 2-line HUD text for single-car dashboards."""
    a_long_f = float(data["controls"][frame, 0])
    a_lat_f = float(data["a_lat"][frame])
    a_tot = math.hypot(a_long_f, a_lat_f)
    a_fric = cfg.mu * cfg.g
    v = float(data["states"][frame, 3])
    fs_label = FAILSAFE_LABELS[int(data["failsafe_mode"][frame])]
    dist_str = (
        f"dist = {data['progress'][frame]:5.1f} m (lap {data['progress'][frame] / track_len:.2f})"
        if periodic
        else f"dist = {data['progress'][frame]:4.1f}/{track_len:.1f} m"
    )
    gen_tag = "" if done else f" | LIVE {n_ready}/{n_total}"
    if paused:
        gen_tag += " [PAUSED]"
    tot_ms_f = float(
        data["solve_ms"][frame]
        + data["lidar_ms"][frame]
        + data["grid_ms"][frame]
        + data["planner_ms"][frame]
        + data["other_ms"][frame]
    )
    return (
        f"t = {t_now:4.1f} s | v/vcap = {v:4.1f}/{data['vcap_0'][frame]:4.1f} m/s | {dist_str} | "
        f"front = {data['d_visible'][frame]:4.1f} m | |g_vis| = {gv_norm:4.1f}{gen_tag}\n"
        f"|a| = {a_tot:4.2f}/{a_fric:.2f} | clr = {data['min_clearance'][frame]:+5.2f} m | "
        f"free = {data['mapped_free_area'][frame]:5.0f} m² | mode = {fs_label} | "
        f"tick = {tot_ms_f:4.1f} ms (mpc {data['solve_ms'][frame]:4.1f}, sfc {data['planner_ms'][frame]:3.1f})"
    )


def format_comparison_hud(
    datas: list[dict],
    readys: list[int],
    unready_flags: list[bool],
    car_names: list[str],
    track_lens: list[float],
    periodics: list[bool],
    t_now: float,
    foc: int,
    frame_view: int,
    all_done: bool,
    n_totals: list[int],
    paused: bool,
) -> str:
    """Formats the wrapped multi-car comparison HUD text (focused line + 2-cars-per-row strip)."""
    n_cars = len(datas)
    gen_tag = "" if all_done else f" | LIVE {min(readys)}/{max(n_totals)}"
    if paused:
        gen_tag += " [PAUSED]"
    if readys[foc] > 0:
        df = datas[foc]
        v_f = float(df["states"][frame_view, 3])
        clr_f = float(df["min_clearance"][frame_view])
        fs_f = FAILSAFE_LABELS[int(df["failsafe_mode"][frame_view])]
        tot_f = float(
            df["solve_ms"][frame_view]
            + df["lidar_ms"][frame_view]
            + df["grid_ms"][frame_view]
            + df["planner_ms"][frame_view]
            + df["other_ms"][frame_view]
        )
        line1 = (
            f"t={t_now:4.1f}s | FOCUS [{foc + 1}/{n_cars}]: {car_names[foc]} | "
            f"v={v_f:4.1f} m/s | clr={clr_f:+5.2f} m | mode={fs_f} | "
            f"tick={tot_f:4.1f}ms (mpc {df['solve_ms'][frame_view]:4.1f}){gen_tag}"
        )
    else:
        line1 = f"t={t_now:4.1f}s | FOCUS [{foc + 1}/{n_cars}]: {car_names[foc]} (waiting...){gen_tag}"

    strip_parts = []
    for i in range(n_cars):
        if not unready_flags[i]:
            di = datas[i]
            lap_i = di["progress"][frame_view] / track_lens[i] if periodics[i] else di["progress"][frame_view]
            unit = "lap" if periodics[i] else "m"
            strip_parts.append(
                f"[{i + 1}] {car_names[i]}: v={di['states'][frame_view, 3]:4.1f} "
                f"{unit}={lap_i:4.2f} clr={di['min_clearance'][frame_view]:+4.2f} "
                f"mpc={di['solve_ms'][frame_view]:4.0f}ms"
            )
        else:
            strip_parts.append(f"[{i + 1}] {car_names[i]}: pending ({readys[i]}/{frame_view + 1})")
    car_rows = ["  |  ".join(strip_parts[j : j + 2]) for j in range(0, len(strip_parts), 2)]
    return "\n".join([line1, *car_rows])


# ---------------------------------------------------------------------------
# Playback State & Shared Visualization Session
# ---------------------------------------------------------------------------


class PlaybackState:
    """Shared playback, focus, view-mode, hue-mode, and trail-filter state machine.

    Also supports dict-style access (`play["frame"]`, `play["paused"]`, `play["mode"]`, ...)
    so existing Matplotlib controls (`TimelineScrubber`, `fig._compare_ctrl["play"]`) stay compatible.
    """

    _KEY_ALIASES = {
        "frame": "frame",
        "paused": "paused",
        "focus": "focus",
        "mode": "view_mode",
        "view_mode": "view_mode",
        "hue_mode": "hue_mode",
        "trail_steps": "trail_steps",
    }

    def __init__(
        self,
        *,
        n_cars: int = 1,
        frame: int = 0,
        paused: bool = False,
        focus: int = 0,
        view_mode: str = "overlay",
        hue_mode: bool = False,
        trail_steps: int | None = None,
        tiled_enabled: bool = False,
    ):
        self.n_cars = max(1, int(n_cars))
        self.tiled_enabled = bool(tiled_enabled)
        self.frame = max(0, int(frame))
        self.paused = bool(paused)
        self.focus = int(focus) % self.n_cars
        self.view_mode = view_mode if (self.tiled_enabled and view_mode in ("overlay", "tiled")) else "overlay"
        self.hue_mode = bool(hue_mode)
        self.trail_steps = None if trail_steps is None else max(0, int(trail_steps))
        self._extras: dict = {}

    def __getitem__(self, key: str):
        attr = self._KEY_ALIASES.get(key)
        if attr is not None:
            return getattr(self, attr)
        return self._extras[key]

    def __setitem__(self, key: str, value) -> None:
        attr = self._KEY_ALIASES.get(key)
        if attr is not None:
            setattr(self, attr, value)
        else:
            self._extras[key] = value

    def get(self, key: str, default=None):
        if key in self._KEY_ALIASES:
            return getattr(self, self._KEY_ALIASES[key])
        return self._extras.get(key, default)

    def clamp_frame(self, n_ready: int, frame: int | None = None) -> int:
        target = self.frame if frame is None else int(frame)
        return max(0, min(target, max(0, int(n_ready) - 1)))

    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    def step_frame(self, delta: int, n_ready: int) -> int:
        if n_ready > 0:
            self.frame = max(0, min(self.frame + int(delta), int(n_ready) - 1))
        return self.frame

    def advance_if_playing(self, frame_view: int, foc_ready: int, foc_done: bool) -> int:
        if not self.paused:
            if frame_view < foc_ready - 1:
                self.frame = frame_view + 1
            elif foc_done and foc_ready > 0:
                self.frame = 0
        return self.frame

    @staticmethod
    def resolve_scrub_frame(t_sec: float, dt: float, n_ready: int) -> int | None:
        if n_ready <= 0:
            return None
        return int(np.clip(round(float(t_sec) / dt), 0, n_ready - 1))

    def set_focus(self, idx: int) -> int:
        self.focus = int(idx) % self.n_cars
        return self.focus

    def cycle_focus(self) -> int:
        return self.set_focus(self.focus + 1)

    def set_view_mode(self, new_mode: str) -> bool:
        if self.tiled_enabled and new_mode in ("overlay", "tiled"):
            self.view_mode = new_mode
            return True
        return False

    def toggle_view_mode(self) -> bool:
        return self.set_view_mode("tiled" if self.view_mode == "overlay" else "overlay")

    def toggle_hue_mode(self) -> bool:
        self.hue_mode = not self.hue_mode
        return self.hue_mode

    def set_trail_from_text(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            self.trail_steps = None
            return True
        try:
            val = int(stripped)
        except ValueError:
            return False
        if val < 0:
            return False
        self.trail_steps = val
        return True

    def trail_start_index(self, frame_view: int, trail_steps: int | None = None) -> int:
        steps = self.trail_steps if trail_steps is None else trail_steps
        if steps is None:
            return 0
        return max(0, int(frame_view) - max(0, int(steps)))

    def compute_unready_flags(
        self,
        frame_view: int,
        readys: list[int],
        focus: int | None = None,
    ) -> list[bool]:
        foc = self.focus if focus is None else int(focus)
        foc_ready = readys[foc]
        return [not (foc_ready > 0 and frame_view < readys[i]) for i in range(self.n_cars)]


class VizSession:
    """Shared single-car / multi-car visualization session state independent of display backend."""

    def __init__(
        self,
        sources: list[dict | LiveSimBuffer],
        *,
        mode: str,
        visual: VisualConfig | None = None,
        view_mode: str = "overlay",
        match_car_color: bool | None = None,
        show_kamm_circle: bool | None = None,
        enable_tiled_view: bool | None = None,
        margin: float = 3.5,
    ):
        if mode not in ("single", "compare"):
            raise ValueError(f"Invalid mode {mode!r}; expected 'single' or 'compare'.")
        if mode == "compare" and len(sources) < 2:
            raise ValueError("Comparison mode requires at least 2 simulation sources.")
        if mode == "single" and len(sources) != 1:
            raise ValueError("Single mode requires exactly 1 simulation source.")
        if view_mode not in ("overlay", "tiled"):
            raise ValueError(f"Invalid view_mode '{view_mode}'; expected 'overlay' or 'tiled'.")

        self.mode = mode
        self.sources = list(sources)
        self.n_cars = len(self.sources)
        self.metas = [extract_source_meta(s) for s in self.sources]
        self.is_live_list = [m.is_live for m in self.metas]
        self.cfgs = [m.cfg for m in self.metas]
        self.tracks = [m.track for m in self.metas]
        self.periodics = [m.periodic for m in self.metas]
        self.track_lens = [m.track_length for m in self.metas]
        self.n_totals = [m.n_total for m in self.metas]
        self.t_alls = [m.time for m in self.metas]
        self.init_poses = [m.init_pose for m in self.metas]

        self.visual = visual if visual is not None else self.cfgs[0].visual_config()
        self.lw_scale = max(0.1, float(self.visual.graph_line_width))
        self.show_kamm = (
            (self.visual.show_kamm_circle if show_kamm_circle is None else bool(show_kamm_circle))
            if mode == "single"
            else False
        )
        self.tiled_enabled = (
            (bool(self.visual.enable_tiled_view) if enable_tiled_view is None else bool(enable_tiled_view))
            if mode == "compare"
            else False
        )
        self.initial_view_mode = view_mode if (self.tiled_enabled and view_mode == "tiled") else "overlay"
        if match_car_color is None:
            self.initial_hue_mode = bool(self.visual.match_path_color_to_car) if mode == "single" else True
        else:
            self.initial_hue_mode = bool(match_car_color)

        if mode == "single":
            self.car_colors = [self.cfgs[0].car_color]
            self.shades_list = [car_hue_shades(self.cfgs[0].car_color)]
            self.car_names = [self.cfgs[0].car_name]
            self.title = f"Stage 8: Zero-Rebuild MPCC + SFCs + Active Perception ({self.cfgs[0].track_type})"
        else:
            self.car_colors, self.shades_list, self.car_names = resolve_car_identities(self.cfgs)
            self.title = f"Stage 8 Multi-Car Comparison: {' vs '.join(self.car_names)} ({self.cfgs[0].track_type})"

        self.xlim, self.ylim = compute_map_bounds(self.tracks, margin=margin)
        self.track_w = self.xlim[1] - self.xlim[0]
        self.track_h = self.ylim[1] - self.ylim[0]

        self.max_t_end = max(max(self.cfgs[i].dt, self.n_totals[i] * self.cfgs[i].dt) for i in range(self.n_cars))
        self.max_speed_all = max(c.max_speed for c in self.cfgs)
        self.max_accel_all = max(c.max_accel for c in self.cfgs)
        self.min_brake_all = min(c.max_brake for c in self.cfgs)
        self.max_steer_deg_all = max(float(np.rad2deg(c.max_steer)) for c in self.cfgs)
        self.dt_ms_ref = float(self.cfgs[0].dt * 1000.0)
        self.interval_ms = int(round(self.dt_ms_ref))

        self.replayers = [
            OccupancyGridReplayer(self.cfgs[i], self.tracks[i], self.init_poses[i])
            for i in range(self.n_cars)
        ]
        self.u_bspline_lists = [
            np.linspace(0.0, float(self.cfgs[i].bspline_n_ctrl - 3), 120)
            for i in range(self.n_cars)
        ]

    def make_playback_state(self, *, start_frame: int = 0, start_paused: bool = False) -> PlaybackState:
        return PlaybackState(
            n_cars=self.n_cars,
            frame=start_frame,
            paused=start_paused,
            focus=0,
            view_mode=self.initial_view_mode,
            hue_mode=self.initial_hue_mode,
            trail_steps=None,
            tiled_enabled=self.tiled_enabled,
        )

    def read_all(self) -> list[dict]:
        return [read_source_arrays(self.sources[i], self.cfgs[i], self.n_totals[i]) for i in range(self.n_cars)]

    def read_single(self) -> dict:
        return read_source_arrays(self.sources[0], self.cfgs[0], self.n_totals[0])

    def ready_count(self, car_idx: int = 0) -> int:
        if self.is_live_list[car_idx]:
            return int(self.sources[car_idx].status()[0])
        return int(self.n_totals[car_idx])

    def request_stop_all(self) -> None:
        for src, is_live in zip(self.sources, self.is_live_list):
            if is_live:
                src.request_stop()


# ---------------------------------------------------------------------------
# Summary Printers & Shared CLI / Session Launcher
# ---------------------------------------------------------------------------


def print_comparison_summary(results: list[dict]) -> None:
    print("\n--- Side-by-Side Comparison Summary ---")
    for res in results:
        if len(res["time"]) == 0:
            continue
        cfg = res["cfg"]
        laps = res["progress"][-1] / res["track_length"]
        n_col = int(np.sum(res["collisions"]))
        n_fs = int(np.sum(res["failsafe_mode"] > 0))
        print(
            f"  [{cfg.car_name}] dist={res['progress'][-1]:.1f}m ({laps:.2f} laps) | "
            f"min_clr={np.min(res['min_clearance']):+.3f}m (col={n_col}, fs={n_fs}) | "
            f"v_max={np.max(res['states'][:, 3]):.2f}m/s | "
            f"mpc_mean={np.mean(res['solve_times_ms']):.1f}ms | "
            f"sfc_mean={np.mean(res['planner_times_ms']):.1f}ms"
        )


def print_single_summary(res: dict, n_steps: int) -> None:
    if len(res["time"]) == 0:
        return
    a_tot = np.hypot(res["controls"][:, 0], res["a_lat"])
    laps = res["progress"][-1] / res["track_length"]
    n_col = int(np.sum(res["collisions"]))
    print(
        f"Stopped/Done ({res['cfg'].track_type}, {len(res['time'])}/{n_steps} steps). "
        f"Dist: {res['progress'][-1]:.1f} m ({laps:.2f} laps) | "
        f"Mapped free: {res['mapped_free_area'][-1]:.1f} m^2 | "
        f"Min 3-circle clr: {np.min(res['min_clearance']):+.3f} m (col={n_col}) | "
        f"Peak |a|: {np.max(a_tot):.2f}/{res['cfg'].mu * res['cfg'].g:.2f} m/s^2 | "
        f"Mean solve: {np.mean(res['solve_times_ms']):.2f} ms | "
        f"Mean plan/SFC: {np.mean(res['planner_times_ms']):.2f} ms"
    )


def build_base_arg_parser(description: str) -> argparse.ArgumentParser:
    """Builds the shared Stage 8 visualizer CLI argument parser used by all display backends."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--load", type=str, default=None, help="Load & resume simulation from .npz file")
    parser.add_argument("--save", type=str, default=None, help="Save checkpoints to .npz path (default: sim_save.npz or --load path)")
    parser.add_argument("--no-save", action="store_true", help="Disable checkpoint saving")
    parser.add_argument("--no-resume", action="store_true", help="View a loaded file without generating more steps")
    parser.add_argument("--track", type=str, default=None, help="Track type: wide_circuit, forked_track, simple_forked_track, blind_loop, dead_end, rectangle, figure8")
    parser.add_argument("--obstacles", action="store_true", help="Enable interior circular obstacles on wide_circuit / forked_track")
    parser.add_argument("--duration", type=float, default=None, help="Target simulation duration [s] (can extend a loaded run)")
    parser.add_argument("--save-every", type=int, default=10, help="Checkpoint interval in simulation steps")
    parser.add_argument("--event-log", type=str, default=None, help="Path for simulation event text log")
    parser.add_argument("--no-event-log", action="store_true", help="Disable simulation event text log")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare 2+ saved .npz checkpoints side-by-side")
    parser.add_argument("--compare-preset", choices=["sfc", "sfc_poly", "sfc_algo", "smooth", "wall", "vis", "tail", "cubic_cushion"], default=None, help="Run a live multi-car A/B comparison preset")
    parser.add_argument("--car", action="append", default=None, help="Repeatable car override for live comparison, e.g. 'name=With SFC,use_sfcs=true'")
    parser.add_argument("--view-mode", choices=["overlay", "tiled"], default="overlay", help="Initial comparison view mode")
    parser.add_argument("--enable-tiled-view", action="store_true", help="Enable deprecated separate-world tiled comparison view")
    parser.add_argument("--show-track-outline", action="store_true", help="Show ground-truth track walls on the map")
    parser.add_argument("--show-track-spline", action="store_true", help="Show ground-truth track centerline spline on the map")
    parser.add_argument("--show-footprint-circles", action="store_true", help="Show 3-circle collision footprint overlay on the map")
    parser.add_argument("--match-car-color", action="store_true", help="Match driven trail and MPC horizon hue to each car's color")
    parser.add_argument("--kamm", action="store_true", help="Show Kamm's circle panel (single-car mode)")
    parser.add_argument("--graph-line-width", type=float, default=None, help="Base telemetry graph line width in pt (default from VisualConfig)")
    return parser


def build_visual_config(args: argparse.Namespace) -> VisualConfig:
    """Applies parsed CLI visualization flags onto a `VisualConfig`."""
    visual = VisualConfig()
    if args.enable_tiled_view:
        visual.enable_tiled_view = True
    if args.show_track_outline:
        visual.show_track_outline = True
    if args.show_track_spline:
        visual.show_track_spline = True
    if args.show_footprint_circles:
        visual.show_footprint_circles = True
    if args.match_car_color:
        visual.match_path_color_to_car = True
    if args.kamm:
        visual.show_kamm_circle = True
    if args.graph_line_width is not None:
        visual.graph_line_width = args.graph_line_width
    return visual


def run_visualizer_cli(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    *,
    run_single_fn: Callable,
    run_compare_fn: Callable,
) -> None:
    """Executes the shared CLI/session lifecycle and dispatches to a display backend."""
    visual = build_visual_config(args)

    if args.compare:
        if len(args.compare) < 2:
            parser.error("--compare requires at least 2 .npz checkpoint paths.")
        comp_sources = [checkpoint_to_source_dict(load_checkpoint(p)) for p in args.compare]
        run_compare_fn(
            comp_sources,
            view_mode=args.view_mode,
            match_car_color=True if args.view_mode == "overlay" else visual.match_path_color_to_car,
            enable_tiled_view=visual.enable_tiled_view,
            visual=visual,
            args=args,
        )
        print_comparison_summary(comp_sources)
        return

    if args.compare_preset or args.car:
        world = WorldConfig()
        if args.track is not None:
            world.track_type = args.track
        if args.obstacles:
            world.add_obstacles = True
        if args.duration is not None:
            world.sim_duration = args.duration

        base_car = CarConfig()
        if args.no_event_log:
            base_car.enable_event_log = False

        if args.compare_preset:
            cars = make_comparison_cars(args.compare_preset, base_car=base_car)
        else:
            cars = [parse_car_spec(spec, idx, base_car=base_car) for idx, spec in enumerate(args.car)]
        if len(cars) < 2:
            parser.error("Live comparison requires at least 2 cars (use --compare-preset or 2+ --car flags).")

        save_prefix = None if args.no_save else (args.save or "sim_compare")
        bufs, workers = start_multi_live_simulation(
            world,
            cars,
            visual=visual,
            save_prefix=save_prefix,
            save_every=args.save_every,
            event_log_prefix=args.event_log,
        )
        try:
            run_compare_fn(
                bufs,
                view_mode=args.view_mode,
                match_car_color=True if args.view_mode == "overlay" else visual.match_path_color_to_car,
                enable_tiled_view=visual.enable_tiled_view,
                visual=visual,
                args=args,
            )
        except KeyboardInterrupt:
            print("\nInterrupted by user; saving checkpoints...")
        finally:
            for b in bufs:
                b.request_stop()
            for w in workers:
                w.join(timeout=5.0)
        print_comparison_summary([b.to_dict() for b in bufs])
        return

    cfg = SimConfig()
    if args.track is not None:
        cfg.track_type = args.track
    if args.obstacles:
        cfg.add_obstacles = True
    if args.no_event_log:
        cfg.enable_event_log = False
    cfg = SimConfig.from_parts(cfg.world_config(), cfg.car_config(), visual)

    save_path = None if args.no_save else (args.save or args.load or "sim_save.npz")
    buf, worker = start_live_simulation(
        cfg=cfg,
        save_path=save_path,
        resume_from=args.load,
        target_duration=args.duration,
        save_every=args.save_every,
        generate=not args.no_resume,
        event_log_path=args.event_log,
    )

    try:
        run_single_fn(
            buf,
            show_kamm_circle=visual.show_kamm_circle,
            match_car_color=True if args.match_car_color else None,
            visual=visual,
            args=args,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user; saving checkpoint...")
    finally:
        if worker is not None:
            buf.request_stop()
            worker.join(timeout=5.0)

    print_single_summary(buf.to_dict(), buf.n_steps)
