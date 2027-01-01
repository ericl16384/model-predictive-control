"""
Stage 8 Web Visualization: Localhost HTML5 Canvas counterpart to `visualize.py`.

Renders the identical Stage 8 dashboard to a local HTTP page (`http://127.0.0.1:8080`
by default) with zero third-party web framework dependencies (uses Python's built-in
`http.server.ThreadingHTTPServer` + pure HTML5 Canvas 2D):
- Single-car live-streaming & playback mode (2D track + pure-greyscale occupancy grid +
  polygon SFCs + local B-spline + active-perception visibility gradient + LiDAR hits +
  3-circle footprint + color-coded MPCC horizon + contingency tail + 4-panel telemetry +
  optional Kamm's Circle)
- Multi-car side-by-side comparison mode (Overlay & optional Tiled views, focus buttons,
  trail-length filter, consolidated car legend, synchronized timelines)
- Full keyboard (`Space`, `Left`/`Right`, `c`, `1`-`9`, `Tab`, `m`) and click/drag
  timeline scrubbing parity with `visualize.py`.

Depends on `config.py`, `world.py`, `sim.py`, `save_load.py`, and `viz_components.py`.
"""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import io
import json
import math
import signal
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from config import (
    CarConfig,
    SimConfig,
    VisualConfig,
    WorldConfig,
    make_comparison_cars,
    parse_car_spec,
)
from save_load import LiveSimBuffer, load_checkpoint
from sim import get_car_circles, start_live_simulation, start_multi_live_simulation
from world import eval_uniform_cubic_bspline_2d, track_wall_points
from viz_components import (
    FAILSAFE_LABELS,
    KAMM_TRAIL_STEPS,
    SFC_EDGE_COLOR,
    SFC_FACE_COLOR,
    SFC_TAIL_EDGE_COLOR,
    SFC_TAIL_FACE_COLOR,
    OccupancyGridReplayer,
    build_masked_segments as _build_masked_segments,
    car_hue_shades,
    car_polygon_points,
    checkpoint_to_source_dict as _checkpoint_to_source_dict,
    compute_optimal_grid as _compute_optimal_grid,
    compute_vis_grad_segments,
    dedup_sfc_polygons as _dedup_sfc_polygons,
    extract_source_meta,
    read_source_arrays as _read_source_arrays,
    resolve_car_identities,
    split_accel_by_limit as _split_accel_by_limit,
    split_horizon_by_limit as _split_horizon_by_limit,
)


def _rgba_css(rgba: tuple[float, float, float, float]) -> str:
    r, g, b, a = rgba
    return f"rgba({int(round(r * 255))}, {int(round(g * 255))}, {int(round(b * 255))}, {a:.3f})"


def _arr_to_list(arr: np.ndarray, decimals: int = 4) -> list:
    if arr is None or arr.size == 0:
        return []
    rounded = np.round(np.asarray(arr, dtype=np.float64), decimals)
    out = []
    for v in rounded.tolist():
        if isinstance(v, float) and not math.isfinite(v):
            out.append(None)
        else:
            out.append(v)
    return out


def _xy_to_lists(xs: np.ndarray, ys: np.ndarray, decimals: int = 4) -> list[list]:
    if xs is None or ys is None or xs.size == 0:
        return [[], []]
    return [_arr_to_list(xs, decimals), _arr_to_list(ys, decimals)]


def _poly_list_to_json(polys: list[np.ndarray], decimals: int = 3) -> list[list[list[float]]]:
    return [np.round(p, decimals).tolist() for p in polys]


def _rgb_to_png_b64(rgb: np.ndarray) -> str:
    # Flip vertically so canvas top-down drawImage matches Matplotlib origin="lower".
    flipped = np.ascontiguousarray(rgb[::-1])
    img = Image.fromarray(flipped, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _format_comparison_hud(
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
            df["solve_ms"][frame_view] + df["lidar_ms"][frame_view]
            + df["grid_ms"][frame_view] + df["planner_ms"][frame_view] + df["other_ms"][frame_view]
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


def _serialize_track_geometry(track: dict, periodic: bool) -> dict:
    wall_polys = track.get("wall_polylines")
    if wall_polys:
        walls = [np.round(np.asarray(p, dtype=np.float64), 3).tolist() for p in wall_polys]
        cap = None
    else:
        left = np.asarray(track["left"], dtype=np.float64)
        right = np.asarray(track["right"], dtype=np.float64)
        walls = [np.round(left, 3).tolist(), np.round(right, 3).tolist()]
        cap = (
            None
            if periodic
            else [
                [round(float(left[-1, 0]), 3), round(float(left[-1, 1]), 3)],
                [round(float(right[-1, 0]), 3), round(float(right[-1, 1]), 3)],
            ]
        )
    obstacles = track.get("obstacles", None)
    obs_list = (
        np.round(np.asarray(obstacles, dtype=np.float64), 3).tolist()
        if obstacles is not None and len(obstacles) > 0
        else []
    )
    center = np.round(np.asarray(track["center"], dtype=np.float64), 3).tolist()
    branch_centers = [
        np.round(np.asarray(b, dtype=np.float64), 3).tolist()
        for b in (track.get("branch_centers") or [])
    ]
    return {
        "walls": walls,
        "cap": cap,
        "obstacles": obs_list,
        "center": center,
        "branch_centers": branch_centers,
    }


def _extract_map_overlays(
    data: dict,
    cfg: SimConfig,
    frame: int,
    u_bspline: np.ndarray,
    start_i: int = 0,
    show_circles: bool = False,
) -> tuple[dict, float]:
    sfc_stride = 1 if cfg.sfc_expansion_mode == "polygon_decomp" else 2
    hz_keys: set = set()
    sfc_corners = data["sfc_corners"]
    if sfc_corners is not None and sfc_corners.shape[0] > frame:
        hz_verts, hz_keys = _dedup_sfc_polygons(sfc_corners[frame], stride=sfc_stride)
    else:
        hz_verts = []

    sfc_tail = data["sfc_tail_corners"]
    if sfc_tail is not None and sfc_tail.shape[0] > frame:
        tl_verts, _ = _dedup_sfc_polygons(sfc_tail[frame], exclude_keys=hz_keys, stride=1)
    else:
        tl_verts = []

    bspline_xy: list[list] = [[], []]
    bspline_ctrl = data["bspline_ctrl"]
    if bspline_ctrl is not None and bspline_ctrl.shape[0] > frame:
        ctrl_f = bspline_ctrl[frame].astype(np.float64)
        if np.any(ctrl_f != 0.0):
            pos_b, _, _ = eval_uniform_cubic_bspline_2d(ctrl_f, u_bspline)
            bspline_xy = _xy_to_lists(pos_b[0], pos_b[1], 3)

    vxs, vys, gv_norm = compute_vis_grad_segments(data, frame, start_i=start_i)

    hit_mask = data["lidar_hits"][frame]
    if np.any(hit_mask):
        ox, oy = data["lidar_origins"][frame]
        ang_h = data["lidar_angles"][frame, hit_mask]
        rng_h = data["lidar_ranges"][frame, hit_mask]
        lidar_xy = _xy_to_lists(ox + rng_h * np.cos(ang_h), oy + rng_h * np.sin(ang_h), 3)
    else:
        lidar_xy = [[], []]

    xf, yf, psif = data["states"][frame, :3]
    xrf, yrf = data["ref_proj"][frame]
    proj_link = [round(float(xf), 3), round(float(xrf), 3), round(float(yf), 3), round(float(yrf), 3)]

    circles = []
    if show_circles:
        for cx, cy in get_car_circles(xf, yf, psif, cfg):
            circles.append([round(float(cx), 3), round(float(cy), 3), round(float(cfg.circle_radius), 3)])

    return {
        "sfc_polys": _poly_list_to_json(hz_verts, 3),
        "sfc_tail_polys": _poly_list_to_json(tl_verts, 3),
        "bspline": bspline_xy,
        "vis_grad": _xy_to_lists(vxs, vys, 3),
        "lidar_hits": lidar_xy,
        "proj_link": proj_link,
        "circles": circles,
    }, gv_norm


def _extract_car_frame(
    data: dict,
    cfg: SimConfig,
    frame: int,
    start_i: int = 0,
    use_hue: bool = True,
    include_splits: bool = True,
) -> dict:
    xi, yi, psii = data["states"][frame, :3]
    car_poly = np.round(car_polygon_points(xi, yi, psii), 3).tolist()
    trail = _xy_to_lists(
        data["states"][start_i : frame + 1, 0],
        data["states"][start_i : frame + 1, 1],
        3,
    )
    if frame > start_i:
        ebx, eby = _build_masked_segments(
            data["states"][start_i : frame + 1, 0],
            data["states"][start_i : frame + 1, 1],
            data["failsafe_mode"][start_i:frame] == 2,
        )
        fs_trail = _xy_to_lists(ebx, eby, 3)
    else:
        fs_trail = [[], []]

    Xp = data["preds"][frame]
    hz_dots = _xy_to_lists(Xp[0, :], Xp[1, :], 3)
    hz_hue = hz_dots if use_hue else [[], []]
    hz_brake: list[list] = [[], []]
    hz_accel: list[list] = [[], []]
    hz_other: list[list] = [[], []]
    if not use_hue and include_splits:
        (bx, by), (ax_s, ay_s), (ox_s, oy_s) = _split_horizon_by_limit(Xp, cfg)
        hz_brake = _xy_to_lists(bx, by, 3)
        hz_accel = _xy_to_lists(ax_s, ay_s, 3)
        hz_other = _xy_to_lists(ox_s, oy_s, 3)

    cp_arr = data["contingency_preds"]
    if cp_arr is not None and cp_arr.shape[0] > frame and np.all(np.isfinite(cp_arr[frame, :2, :])):
        tail = _xy_to_lists(cp_arr[frame, 0, :], cp_arr[frame, 1, :], 3)
    else:
        tail = [[], []]

    return {
        "visible": True,
        "car_poly": car_poly,
        "trail": trail,
        "fs_trail": fs_trail,
        "hz_dots": hz_dots,
        "hz_hue": hz_hue,
        "hz_brake": hz_brake,
        "hz_accel": hz_accel,
        "hz_other": hz_other,
        "tail": tail,
    }


class _WebVizSession:
    """Thread-safe backend adapter serving both single-car and multi-car Stage 8 dashboards."""

    def __init__(
        self,
        sources: list[dict | LiveSimBuffer],
        *,
        mode: str,
        visual: VisualConfig,
        view_mode: str = "overlay",
        match_car_color: bool = False,
        show_kamm_circle: bool = False,
        enable_tiled_view: bool = False,
        start_frame: int = 0,
        start_paused: bool = False,
    ):
        self.mode = mode  # "single" or "compare"
        self.sources = sources
        self.n_cars = len(sources)
        self.metas = [extract_source_meta(s) for s in sources]
        self.cfgs = [m.cfg for m in self.metas]
        self.tracks = [m.track for m in self.metas]
        self.periodics = [m.periodic for m in self.metas]
        self.track_lens = [m.track_length for m in self.metas]
        self.n_totals = [m.n_total for m in self.metas]
        self.t_alls = [m.time for m in self.metas]
        self.init_poses = [m.init_pose for m in self.metas]
        self.is_live_list = [m.is_live for m in self.metas]

        self.visual = visual
        self.show_kamm = bool(show_kamm_circle) if mode == "single" else False
        self.tiled_enabled = bool(enable_tiled_view) if mode == "compare" else False
        self.view_mode = view_mode if (self.tiled_enabled and view_mode in ("overlay", "tiled")) else "overlay"
        self.match_car_color = bool(match_car_color)
        self.start_frame = max(0, int(start_frame))
        self.start_paused = bool(start_paused)

        if mode == "single":
            self.car_colors = [self.cfgs[0].car_color]
            self.shades_list = [car_hue_shades(self.cfgs[0].car_color)]
            self.car_names = [self.cfgs[0].car_name]
        else:
            self.car_colors, self.shades_list, self.car_names = resolve_car_identities(self.cfgs)

        all_walls = np.vstack([track_wall_points(tr) for tr in self.tracks])
        margin = 3.5
        self.xlim = [float(all_walls[:, 0].min() - margin), float(all_walls[:, 0].max() + margin)]
        self.ylim = [float(all_walls[:, 1].min() - margin), float(all_walls[:, 1].max() + margin)]

        self.replayers = [
            OccupancyGridReplayer(self.cfgs[i], self.tracks[i], self.init_poses[i])
            for i in range(self.n_cars)
        ]
        self.u_bspline_lists = [
            np.linspace(0.0, float(self.cfgs[i].bspline_n_ctrl - 3), 120)
            for i in range(self.n_cars)
        ]
        self._lock = threading.Lock()
        self._png_cache: OrderedDict[tuple[int, int], str] = OrderedDict()
        self._png_cache_max = 400

    def _get_occ_png(self, car_idx: int, frame: int, data: dict) -> str:
        key = (car_idx, frame)
        cached = self._png_cache.get(key)
        if cached is not None:
            self._png_cache.move_to_end(key)
            return cached
        self.replayers[car_idx].sync(frame, data)
        b64 = _rgb_to_png_b64(self.replayers[car_idx].grid.to_rgb())
        self._png_cache[key] = b64
        if len(self._png_cache) > self._png_cache_max:
            self._png_cache.popitem(last=False)
        return b64

    def get_init_payload(self) -> dict:
        if self.mode == "single":
            cfg0 = self.cfgs[0]
            title = f"Stage 8: Zero-Rebuild MPCC + SFCs + Active Perception ({cfg0.track_type})"
        else:
            title = f"Stage 8 Multi-Car Comparison: {' vs '.join(self.car_names)} ({self.cfgs[0].track_type})"

        max_t_end = max(max(self.cfgs[i].dt, self.n_totals[i] * self.cfgs[i].dt) for i in range(self.n_cars))
        max_speed_all = max(c.max_speed for c in self.cfgs)
        max_accel_all = max(c.max_accel for c in self.cfgs)
        min_brake_all = min(c.max_brake for c in self.cfgs)
        max_steer_deg_all = max(float(np.rad2deg(c.max_steer)) for c in self.cfgs)
        track_w = self.xlim[1] - self.xlim[0]
        track_h = self.ylim[1] - self.ylim[0]
        tile_rows, tile_cols = _compute_optimal_grid(self.n_cars, 9.0, 6.5, track_w, track_h)

        cars_meta = []
        for i in range(self.n_cars):
            c = self.cfgs[i]
            cars_meta.append({
                "name": self.car_names[i],
                "color": self.car_colors[i],
                "shades": self.shades_list[i],
                "dt": float(c.dt),
                "dt_ms": float(c.dt * 1000.0),
                "max_speed": float(c.max_speed),
                "max_accel": float(c.max_accel),
                "max_brake": float(c.max_brake),
                "max_steer_deg": float(np.rad2deg(c.max_steer)),
                "a_fric": float(c.mu * c.g),
                "periodic": bool(self.periodics[i]),
                "track_length": float(self.track_lens[i]),
                "n_total": int(self.n_totals[i]),
                "grid_extent": [float(v) for v in self.replayers[i].grid.extent],
                "track": _serialize_track_geometry(self.tracks[i], self.periodics[i]),
            })

        return {
            "mode": self.mode,
            "title": title,
            "n_cars": self.n_cars,
            "dt_ms": int(round(self.cfgs[0].dt * 1000.0)),
            "dt": float(self.cfgs[0].dt),
            "max_t_end": float(max_t_end),
            "max_speed_all": float(max_speed_all),
            "max_accel_all": float(max_accel_all),
            "min_brake_all": float(min_brake_all),
            "max_steer_deg_all": float(max_steer_deg_all),
            "xlim": self.xlim,
            "ylim": self.ylim,
            "tile_grid": [tile_rows, tile_cols],
            "sfc_styles": {
                "face": _rgba_css(SFC_FACE_COLOR),
                "edge": _rgba_css(SFC_EDGE_COLOR),
                "tail_face": _rgba_css(SFC_TAIL_FACE_COLOR),
                "tail_edge": _rgba_css(SFC_TAIL_EDGE_COLOR),
            },
            "visual": {
                "show_track_outline": bool(self.visual.show_track_outline),
                "show_track_spline": bool(self.visual.show_track_spline),
                "show_footprint_circles": bool(self.visual.show_footprint_circles),
                "match_car_color": self.match_car_color,
                "show_kamm_circle": self.show_kamm,
                "graph_line_width": max(0.1, float(self.visual.graph_line_width)),
                "enable_tiled_view": self.tiled_enabled,
                "view_mode": self.view_mode,
                "start_frame": self.start_frame,
                "start_paused": self.start_paused,
            },
            "cars": cars_meta,
        }

    def get_telemetry_payload(self, focus: int = 0) -> dict:
        foc = max(0, min(self.n_cars - 1, int(focus)))
        with self._lock:
            datas = [_read_source_arrays(self.sources[i], self.cfgs[i], self.n_totals[i]) for i in range(self.n_cars)]
            readys = [int(d["n_ready"]) for d in datas]
            dones = [bool(d["done"]) for d in datas]
            errs = [d["err"] for d in datas]

            if self.mode == "single":
                d = datas[0]
                nr = readys[0]
                cfg = self.cfgs[0]
                if nr == 0:
                    return {"readys": readys, "dones": dones, "errs": errs, "empty": True}
                ts = self.t_alls[0][:nr]
                vs = d["states"][:nr, 3]
                a_long = d["controls"][:nr, 0]
                a_lat = d["a_lat"][:nr]
                (ab_x, ab_y), (aa_x, aa_y), (ao_x, ao_y) = _split_accel_by_limit(ts, a_long, a_lat, cfg)
                power = np.minimum(cfg.max_accel, cfg.power_to_mass / (vs + 0.1))
                steer_deg = np.rad2deg(d["states"][:nr, 4])
                s_ms = d["solve_ms"][:nr]
                l_ms = d["lidar_ms"][:nr]
                g_ms = d["grid_ms"][:nr]
                p_ms = d["planner_ms"][:nr]
                o_ms = d["other_ms"][:nr]
                peak_ms = float(np.max(s_ms + l_ms + g_ms + p_ms + o_ms)) if nr > 0 else 0.0
                return {
                    "readys": readys,
                    "dones": dones,
                    "errs": errs,
                    "empty": False,
                    "ts": _arr_to_list(ts, 3),
                    "v": _arr_to_list(vs, 3),
                    "v_theta": _arr_to_list(d["v_theta"][:nr], 3),
                    "vcap_0": _arr_to_list(d["vcap_0"][:nr], 3),
                    "a_brake": _xy_to_lists(ab_x, ab_y, 3),
                    "a_accel": _xy_to_lists(aa_x, aa_y, 3),
                    "a_other": _xy_to_lists(ao_x, ao_y, 3),
                    "power": _arr_to_list(power, 3),
                    "steer_deg": _arr_to_list(steer_deg, 3),
                    "solve_ms": _arr_to_list(s_ms, 2),
                    "lidar_ms": _arr_to_list(l_ms, 2),
                    "grid_ms": _arr_to_list(g_ms, 2),
                    "planner_ms": _arr_to_list(p_ms, 2),
                    "other_ms": _arr_to_list(o_ms, 2),
                    "peak_ms": round(peak_ms, 2),
                    "a_lat": _arr_to_list(a_lat, 3) if self.show_kamm else [],
                    "a_long": _arr_to_list(a_long, 3) if self.show_kamm else [],
                }

            series = []
            peak_ms = 0.0
            for i in range(self.n_cars):
                nr = readys[i]
                if nr == 0:
                    series.append({"ts": [], "v": [], "a_long": [], "steer_deg": [], "solve_ms": []})
                    continue
                d = datas[i]
                ts = self.t_alls[i][:nr]
                s_ms = d["solve_ms"][:nr]
                peak_ms = max(peak_ms, float(np.max(s_ms)))
                series.append({
                    "ts": _arr_to_list(ts, 3),
                    "v": _arr_to_list(d["states"][:nr, 3], 3),
                    "a_long": _arr_to_list(d["controls"][:nr, 0], 3),
                    "steer_deg": _arr_to_list(np.rad2deg(d["states"][:nr, 4]), 3),
                    "solve_ms": _arr_to_list(s_ms, 2),
                })

            nr_f = readys[foc]
            if nr_f > 0:
                df = datas[foc]
                ts_f = self.t_alls[foc][:nr_f]
                vs_f = df["states"][:nr_f, 3]
                power_f = np.minimum(self.cfgs[foc].max_accel, self.cfgs[foc].power_to_mass / (vs_f + 0.1))
                focus_extra = {
                    "ts": _arr_to_list(ts_f, 3),
                    "v_theta": _arr_to_list(df["v_theta"][:nr_f], 3),
                    "power": _arr_to_list(power_f, 3),
                }
            else:
                focus_extra = {"ts": [], "v_theta": [], "power": []}

            return {
                "readys": readys,
                "dones": dones,
                "errs": errs,
                "empty": max(readys) == 0,
                "focus": foc,
                "series": series,
                "focus_extra": focus_extra,
                "peak_ms": round(peak_ms, 2),
            }

    def get_frame_payload(
        self,
        frame: int,
        focus: int = 0,
        trail_steps: int | None = None,
        view_mode: str = "overlay",
        hue_mode: bool = False,
        paused: bool = False,
    ) -> dict:
        foc = max(0, min(self.n_cars - 1, int(focus)))
        with self._lock:
            datas = [_read_source_arrays(self.sources[i], self.cfgs[i], self.n_totals[i]) for i in range(self.n_cars)]
            readys = [int(d["n_ready"]) for d in datas]
            dones = [bool(d["done"]) for d in datas]
            all_done = all(dones)
            errs = [d["err"] for d in datas]

            if self.mode == "single":
                d = datas[0]
                nr = readys[0]
                cfg = self.cfgs[0]
                if nr == 0:
                    hud = f"ERROR: {errs[0]}" if errs[0] else f"Generating step 0/{self.n_totals[0]}..."
                    return {"empty": True, "readys": readys, "dones": dones, "hud": hud}
                f = max(0, min(int(frame), nr - 1))
                occ_b64 = self._get_occ_png(0, f, d)
                overlays, gv_norm = _extract_map_overlays(
                    d, cfg, f, self.u_bspline_lists[0], start_i=0,
                    show_circles=bool(self.visual.show_footprint_circles),
                )
                car_frame = _extract_car_frame(d, cfg, f, start_i=0, use_hue=bool(hue_mode), include_splits=True)
                t_now = float(self.t_alls[0][f])
                a_long_f = float(d["controls"][f, 0])
                a_lat_f = float(d["a_lat"][f])
                a_tot = math.hypot(a_long_f, a_lat_f)
                a_fric = cfg.mu * cfg.g
                v = float(d["states"][f, 3])
                fs_label = FAILSAFE_LABELS[int(d["failsafe_mode"][f])]
                dist_str = (
                    f"dist = {d['progress'][f]:5.1f} m (lap {d['progress'][f] / self.track_lens[0]:.2f})"
                    if self.periodics[0]
                    else f"dist = {d['progress'][f]:4.1f}/{self.track_lens[0]:.1f} m"
                )
                gen_tag = "" if dones[0] else f" | LIVE {nr}/{self.n_totals[0]}"
                if paused:
                    gen_tag += " [PAUSED]"
                tot_ms_f = float(
                    d["solve_ms"][f] + d["lidar_ms"][f] + d["grid_ms"][f]
                    + d["planner_ms"][f] + d["other_ms"][f]
                )
                hud = (
                    f"t = {t_now:4.1f} s | v/vcap = {v:4.1f}/{d['vcap_0'][f]:4.1f} m/s | {dist_str} | "
                    f"front = {d['d_visible'][f]:4.1f} m | |g_vis| = {gv_norm:4.1f}{gen_tag}\n"
                    f"|a| = {a_tot:4.2f}/{a_fric:.2f} | clr = {d['min_clearance'][f]:+5.2f} m | "
                    f"free = {d['mapped_free_area'][f]:5.0f} m² | mode = {fs_label} | "
                    f"tick = {tot_ms_f:4.1f} ms (mpc {d['solve_ms'][f]:4.1f}, sfc {d['planner_ms'][f]:3.1f})"
                )
                kamm = None
                if self.show_kamm:
                    s_idx = max(0, f - KAMM_TRAIL_STEPS)
                    kamm = {
                        "trail_x": _arr_to_list(d["a_lat"][s_idx : f + 1], 3),
                        "trail_y": _arr_to_list(d["controls"][s_idx : f + 1, 0], 3),
                        "dot": [round(a_lat_f, 3), round(a_long_f, 3)],
                    }
                return {
                    "empty": False,
                    "frame": f,
                    "t_now": round(t_now, 4),
                    "readys": readys,
                    "dones": dones,
                    "all_done": all_done,
                    "hud": hud,
                    "occ_png": occ_b64,
                    "overlays": overlays,
                    "car": car_frame,
                    "kamm": kamm,
                }

            # Multi-car comparison mode
            if max(readys) == 0:
                err_msgs = [e for e in errs if e is not None]
                hud = f"ERROR: {err_msgs[0]}" if err_msgs else f"Generating step 0/{max(self.n_totals)}..."
                return {"empty": True, "readys": readys, "dones": dones, "all_done": all_done, "hud": hud}

            foc_ready = readys[foc]
            f = max(0, min(int(frame), max(0, foc_ready - 1)))
            t_start = 0 if trail_steps is None else max(0, f - max(0, int(trail_steps)))
            unready_flags = [not (foc_ready > 0 and f < readys[i]) for i in range(self.n_cars)]
            t_now = float(self.t_alls[foc][f]) if foc_ready > 0 else 0.0
            hud = _format_comparison_hud(
                datas, readys, unready_flags, self.car_names, self.track_lens, self.periodics,
                t_now, foc, f, all_done, self.n_totals, paused,
            )

            eff_view = view_mode if (self.tiled_enabled and view_mode == "tiled") else "overlay"
            if eff_view == "overlay":
                if foc_ready > 0:
                    occ_b64 = self._get_occ_png(foc, f, datas[foc])
                    overlays, _ = _extract_map_overlays(
                        datas[foc], self.cfgs[foc], f, self.u_bspline_lists[foc],
                        start_i=t_start, show_circles=bool(self.visual.show_footprint_circles),
                    )
                else:
                    occ_b64 = None
                    overlays = None

                cars_out = []
                for i in range(self.n_cars):
                    if unready_flags[i]:
                        cars_out.append({"visible": False})
                        continue
                    use_hue_i = True if i != foc else bool(hue_mode)
                    cars_out.append(
                        _extract_car_frame(
                            datas[i], self.cfgs[i], f, start_i=t_start,
                            use_hue=use_hue_i, include_splits=(i == foc),
                        )
                    )
                return {
                    "empty": False,
                    "view_mode": "overlay",
                    "frame": f,
                    "focus": foc,
                    "t_now": round(t_now, 4),
                    "readys": readys,
                    "dones": dones,
                    "all_done": all_done,
                    "unready_flags": unready_flags,
                    "hud": hud,
                    "occ_png": occ_b64,
                    "overlays": overlays,
                    "cars": cars_out,
                }

            # Tiled view
            tiles = []
            for i in range(self.n_cars):
                if unready_flags[i]:
                    tiles.append({"unready": True})
                    continue
                occ_b64 = self._get_occ_png(i, f, datas[i])
                overlays, _ = _extract_map_overlays(
                    datas[i], self.cfgs[i], f, self.u_bspline_lists[i],
                    start_i=t_start, show_circles=bool(self.visual.show_footprint_circles),
                )
                car_f = _extract_car_frame(
                    datas[i], self.cfgs[i], f, start_i=t_start,
                    use_hue=bool(hue_mode), include_splits=True,
                )
                tiles.append({
                    "unready": False,
                    "occ_png": occ_b64,
                    "overlays": overlays,
                    "car": car_f,
                })
            return {
                "empty": False,
                "view_mode": "tiled",
                "frame": f,
                "focus": foc,
                "t_now": round(t_now, 4),
                "readys": readys,
                "dones": dones,
                "all_done": all_done,
                "unready_flags": unready_flags,
                "hud": hud,
                "tiles": tiles,
            }


_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage 8 MPCC Visualizer</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%;
    background: #ffffff;
    color: #111111;
    font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif;
    overflow: hidden;
    user-select: none;
  }
  #root {
    width: 100vw; height: 100vh;
    display: grid;
    grid-template-columns: 1.65fr 1.0fr;
    gap: 10px;
    padding: 8px 12px 8px 10px;
  }
  #left-col {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    gap: 4px;
  }
  #hud {
    font-family: "DejaVu Sans Mono", "Liberation Mono", Consolas, monospace;
    font-size: 11px;
    line-height: 1.35;
    white-space: pre;
    overflow: hidden;
    text-overflow: ellipsis;
    padding: 2px 4px;
    flex: 0 0 auto;
    color: #111111;
  }
  #map-area {
    flex: 1 1 auto;
    min-height: 0;
    position: relative;
    display: flex;
    flex-direction: column;
  }
  #map-canvas {
    width: 100%;
    height: 100%;
    display: block;
  }
  #kamm-area {
    flex: 0 0 36%;
    min-height: 0;
    display: none;
  }
  #kamm-canvas {
    width: 100%;
    height: 100%;
    display: block;
  }
  #compare-bar {
    flex: 0 0 30px;
    display: none;
    gap: 6px;
    align-items: stretch;
    padding: 1px 0;
  }
  .cmp-btn {
    border: 1px solid #adb5bd;
    border-radius: 2px;
    background: #f1f3f5;
    color: #222222;
    font-size: 11px;
    cursor: pointer;
    padding: 0 6px;
    position: relative;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
  }
  .cmp-btn:disabled {
    cursor: default;
    color: #777777;
  }
  .cmp-btn.unready::before {
    content: "";
    position: absolute;
    inset: 0;
    background: repeating-linear-gradient(
      -55deg,
      transparent 0px, transparent 5px,
      rgba(34,34,34,0.38) 5px, rgba(34,34,34,0.38) 6.5px
    );
    pointer-events: none;
  }
  .cmp-btn span {
    position: relative;
    z-index: 1;
    padding: 1px 3px;
    border-radius: 2px;
  }
  #trail-input {
    border: 1px solid #888888;
    border-radius: 2px;
    padding: 0 6px;
    font-size: 11px;
    background: #ffffff;
    color: #111111;
    outline: none;
    min-width: 90px;
  }
  #trail-input:focus {
    border: 2px solid #2b6cb0;
    background: #d6e0ec;
  }
  #trail-input::placeholder {
    color: #888888;
    font-style: italic;
  }
  #right-col {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    gap: 4px;
  }
  #car-legend-strip {
    flex: 0 0 24px;
    display: none;
    align-self: center;
    align-items: center;
    justify-content: center;
    gap: 12px;
    border: 1px solid #cccccc;
    border-radius: 3px;
    background: rgba(255,255,255,0.92);
    font-size: 10.5px;
    padding: 0 10px;
    flex-wrap: wrap;
  }
  .car-leg-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .car-leg-swatch {
    display: inline-block;
    width: 18px;
    height: 2.5px;
  }
  #telemetry-wrap {
    flex: 1 1 auto;
    min-height: 0;
    display: grid;
    grid-template-rows: 1.0fr 1.0fr 0.9fr 1.08fr;
    gap: 3px;
  }
  .tel-canvas {
    width: 100%;
    height: 100%;
    min-height: 0;
    display: block;
    cursor: crosshair;
  }
</style>
</head>
<body>
<div id="root">
  <div id="left-col">
    <div id="hud">Loading Stage 8 visualizer...</div>
    <div id="map-area">
      <canvas id="map-canvas"></canvas>
    </div>
    <div id="kamm-area">
      <canvas id="kamm-canvas"></canvas>
    </div>
    <div id="compare-bar"></div>
  </div>
  <div id="right-col">
    <div id="car-legend-strip"></div>
    <div id="telemetry-wrap">
      <canvas id="tel-v" class="tel-canvas"></canvas>
      <canvas id="tel-a" class="tel-canvas"></canvas>
      <canvas id="tel-delta" class="tel-canvas"></canvas>
      <canvas id="tel-prof" class="tel-canvas"></canvas>
    </div>
  </div>
</div>

<script>
(function() {
  const DPR = window.devicePixelRatio || 1;
  const hudEl = document.getElementById("hud");
  const mapCanvas = document.getElementById("map-canvas");
  const kammArea = document.getElementById("kamm-area");
  const kammCanvas = document.getElementById("kamm-canvas");
  const compareBar = document.getElementById("compare-bar");
  const carLegendStrip = document.getElementById("car-legend-strip");
  const telCanvases = {
    v: document.getElementById("tel-v"),
    a: document.getElementById("tel-a"),
    delta: document.getElementById("tel-delta"),
    prof: document.getElementById("tel-prof"),
  };

  let initData = null;
  let telemetryData = null;
  let lastFrameData = null;
  let occImgCache = new Map();

  const play = {
    frame: 0,
    paused: false,
    focus: 0,
    viewMode: "overlay",
    hueMode: false,
    trailSteps: null,
    lastReadys: [],
    lastFocusTelemetry: -1,
    fetching: false,
  };

  let modeBtn = null;
  let focusBtns = [];
  let trailInput = null;
  let telPlotBoxes = {};

  function resizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    const tw = Math.round(w * DPR);
    const th = Math.round(h * DPR);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    return { ctx, w, h };
  }

  function niceTicks(vmin, vmax, targetCount) {
    const span = vmax - vmin;
    if (span <= 0) return [vmin];
    const rough = span / Math.max(1, targetCount);
    const mag = Math.pow(10, Math.floor(Math.log10(rough)));
    const norm = rough / mag;
    let step;
    if (norm < 1.5) step = 1 * mag;
    else if (norm < 3.5) step = 2 * mag;
    else if (norm < 7.5) step = 5 * mag;
    else step = 10 * mag;
    const start = Math.ceil(vmin / step - 1e-9) * step;
    const ticks = [];
    for (let v = start; v <= vmax + 1e-9; v += step) {
      ticks.push(Math.abs(v) < 1e-9 ? 0 : Number(v.toPrecision(10)));
    }
    return ticks;
  }

  function formatTick(v) {
    if (Math.abs(v) < 1e-9) return "0";
    if (Number.isInteger(v)) return String(v);
    return String(Number(v.toFixed(2)));
  }

  function drawPolyline(ctx, xs, ys, xFn, yFn, style) {
    if (!xs || xs.length === 0) return;
    ctx.save();
    ctx.strokeStyle = style.color;
    ctx.lineWidth = style.lw || 1.2;
    ctx.globalAlpha = style.alpha !== undefined ? style.alpha : 1.0;
    if (style.dash) ctx.setLineDash(style.dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < xs.length; i++) {
      const x = xs[i], y = ys[i];
      if (x === null || y === null || Number.isNaN(x) || Number.isNaN(y)) {
        started = false;
        continue;
      }
      const px = xFn(x), py = yFn(y);
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawMarkers(ctx, xs, ys, xFn, yFn, color, radius, alpha) {
    if (!xs || xs.length === 0) return;
    ctx.save();
    ctx.fillStyle = color;
    ctx.globalAlpha = alpha !== undefined ? alpha : 1.0;
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      const x = xs[i], y = ys[i];
      if (x === null || y === null || Number.isNaN(x) || Number.isNaN(y)) continue;
      const px = xFn(x), py = yFn(y);
      ctx.moveTo(px + radius, py);
      ctx.arc(px, py, radius, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.restore();
  }

  function drawPolygons(ctx, polys, xFn, yFn, fillStyle, strokeStyle, lw, dash) {
    if (!polys || polys.length === 0) return;
    ctx.save();
    if (dash) ctx.setLineDash(dash);
    ctx.lineWidth = lw;
    for (const poly of polys) {
      if (!poly || poly.length < 3) continue;
      ctx.beginPath();
      ctx.moveTo(xFn(poly[0][0]), yFn(poly[0][1]));
      for (let i = 1; i < poly.length; i++) {
        ctx.lineTo(xFn(poly[i][0]), yFn(poly[i][1]));
      }
      ctx.closePath();
      if (fillStyle) {
        ctx.fillStyle = fillStyle;
        ctx.fill();
      }
      if (strokeStyle) {
        ctx.strokeStyle = strokeStyle;
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  function drawLegendBox(ctx, items, anchorX, anchorY, opts) {
    if (!items || items.length === 0) return;
    const fontSize = opts.fontSize || 9.5;
    const ncol = Math.min(opts.ncol || 4, items.length);
    const nrows = Math.ceil(items.length / ncol);
    ctx.save();
    ctx.font = `${fontSize}px "DejaVu Sans", Arial, sans-serif`;

    const colWidths = new Array(ncol).fill(0);
    const swatchW = 18;
    const gapText = 5;
    const colPad = 10;
    for (let idx = 0; idx < items.length; idx++) {
      const c = Math.floor(idx / nrows);
      const w = swatchW + gapText + ctx.measureText(items[idx].label).width;
      if (w > colWidths[c]) colWidths[c] = w;
    }
    const padX = 8, padY = 5;
    const rowH = fontSize + 4;
    const boxW = padX * 2 + colWidths.reduce((a, b) => a + b, 0) + colPad * Math.max(0, ncol - 1);
    const boxH = padY * 2 + nrows * rowH;

    let bx = anchorX;
    let by = anchorY;
    if (opts.align === "lower-center") {
      bx = anchorX - boxW / 2;
      by = anchorY - boxH;
    } else if (opts.align === "lower-right") {
      bx = anchorX - boxW;
      by = anchorY - boxH;
    } else if (opts.align === "upper-right") {
      bx = anchorX - boxW;
      by = anchorY;
    }

    ctx.fillStyle = `rgba(255,255,255,${opts.alpha || 0.90})`;
    ctx.strokeStyle = "#cccccc";
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    ctx.roundRect(bx, by, boxW, boxH, 3);
    ctx.fill();
    ctx.stroke();

    let colX = bx + padX;
    for (let c = 0; c < ncol; c++) {
      for (let r = 0; r < nrows; r++) {
        const idx = c * nrows + r;
        if (idx >= items.length) continue;
        const item = items[idx];
        const cy = by + padY + r * rowH + rowH / 2;
        if (item.kind === "patch") {
          ctx.fillStyle = item.fill || "transparent";
          ctx.strokeStyle = item.stroke || "#333333";
          ctx.lineWidth = item.lw || 1;
          if (item.dash) ctx.setLineDash(item.dash);
          else ctx.setLineDash([]);
          ctx.fillRect(colX, cy - 4, swatchW, 8);
          ctx.strokeRect(colX, cy - 4, swatchW, 8);
          ctx.setLineDash([]);
        } else if (item.kind === "dot") {
          ctx.fillStyle = item.color;
          ctx.beginPath();
          ctx.arc(colX + swatchW / 2, cy, 2.5, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.strokeStyle = item.color;
          ctx.lineWidth = item.lw || 1.5;
          if (item.dash) ctx.setLineDash(item.dash);
          else ctx.setLineDash([]);
          ctx.beginPath();
          ctx.moveTo(colX, cy);
          ctx.lineTo(colX + swatchW, cy);
          ctx.stroke();
          ctx.setLineDash([]);
          if (item.marker) {
            ctx.fillStyle = item.color;
            ctx.beginPath();
            ctx.arc(colX + swatchW / 2, cy, 2.1, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.fillStyle = "#111111";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(item.label, colX + swatchW + gapText, cy + 0.5);
      }
      colX += colWidths[c] + colPad;
    }
    ctx.restore();
  }

  function getCachedImage(b64, onLoad) {
    if (!b64) return null;
    let entry = occImgCache.get(b64);
    if (entry) return entry.ready ? entry.img : null;
    if (occImgCache.size > 120) {
      const firstKey = occImgCache.keys().next().value;
      occImgCache.delete(firstKey);
    }
    const img = new Image();
    entry = { img, ready: false };
    occImgCache.set(b64, entry);
    img.onload = () => {
      entry.ready = true;
      onLoad();
    };
    img.src = "data:image/png;base64," + b64;
    return null;
  }

  function buildSingleLegendItems() {
    const v = initData.visual;
    const sfc = initData.sfc_styles;
    const sh = initData.cars[0].shades;
    const track0 = initData.cars[0].track;
    const items = [];
    if (v.show_track_outline) {
      items.push({ kind: "line", color: "#222222", lw: 1.2, label: "True walls" });
      if (track0.obstacles.length > 0) {
        items.push({ kind: "patch", fill: "#444444", stroke: "#111111", lw: 1.0, label: "Obstacles" });
      }
    }
    items.push({ kind: "patch", fill: sfc.tail_face, stroke: sfc.tail_edge, lw: 0.9, dash: [3, 2], label: "SFC tail" });
    items.push({ kind: "patch", fill: sfc.face, stroke: sfc.edge, lw: 0.9, label: "SFC corridors" });
    items.push({ kind: "line", color: play.hueMode ? sh.trail : "#1f77b4", lw: 1.2, marker: true, label: "Driven" });
    if (v.show_track_spline) {
      items.push({ kind: "line", color: "#7b2cbf", lw: 1.2, dash: [2, 2], label: "Track centerline" });
    }
    items.push({ kind: "line", color: "#00b4d8", lw: 1.4, dash: [4, 2], label: "Local B-spline" });
    items.push({ kind: "line", color: "magenta", lw: 1.1, dash: [2, 2], label: "Spline projection" });
    items.push({ kind: "line", color: sh.horizon, lw: 1.6, label: "MPC: horizon (hue)" });
    items.push({ kind: "line", color: "#ff7f0e", lw: 1.2, label: "MPC: other" });
    items.push({ kind: "line", color: "#ffd700", lw: 1.2, label: "MPC: fric+accel" });
    items.push({ kind: "line", color: "#d62728", lw: 1.2, label: "MPC: fric+brake" });
    items.push({ kind: "line", color: play.hueMode ? sh.tail : "#9b59b6", lw: 1.4, dash: [4, 2], marker: true, label: "Contingency braking tail" });
    items.push({ kind: "line", color: "#ff0040", lw: 1.8, label: "Driven: FAILSAFE_BRAKE" });
    items.push({ kind: "line", color: "#32cd32", lw: 1.5, label: "Active vis grad" });
    items.push({ kind: "dot", color: "#ff1a1a", label: "LiDAR hits" });
    if (v.show_footprint_circles) {
      items.push({ kind: "line", color: "#17becf", lw: 1.2, dash: [4, 2], label: "3-circle footprint" });
    }
    return items;
  }

  function buildCompareLegendItems() {
    const items = [];
    if (initData.visual.show_track_outline) {
      items.push({ kind: "line", color: "#222222", lw: 1.2, label: "True walls" });
    }
    for (let i = 0; i < initData.n_cars; i++) {
      items.push({
        kind: "line",
        color: initData.cars[i].shades.trail,
        lw: 1.4,
        marker: true,
        label: initData.cars[i].name,
      });
    }
    return items;
  }

  function drawSingleMapSubrect(ctx, box, track, gridExtent, occB64, overlays, carFrames, carSpecs, opts) {
    const [xmin, xmax] = initData.xlim;
    const [ymin, ymax] = initData.ylim;
    const xSpan = xmax - xmin;
    const ySpan = ymax - ymin;

    // Equal-aspect box centered inside `box` (anchor N if show_kamm)
    const scale = Math.min(box.w / xSpan, box.h / ySpan);
    const pw = xSpan * scale;
    const ph = ySpan * scale;
    const px0 = box.x + (box.w - pw) / 2;
    const py0 = opts.anchorTop ? box.y : box.y + (box.h - ph) / 2;

    const xFn = (x) => px0 + ((x - xmin) / xSpan) * pw;
    const yFn = (y) => py0 + ph - ((y - ymin) / ySpan) * ph;

    // Draw legend above top of axes
    if (opts.legendItems && opts.legendItems.length > 0) {
      drawLegendBox(ctx, opts.legendItems, px0 + pw / 2, py0 - 6, {
        align: "lower-center",
        ncol: opts.legendNcol || 4,
        fontSize: opts.legendFontSize || 9.0,
        alpha: 0.90,
      });
    }
    if (opts.title) {
      ctx.save();
      ctx.font = `bold 11px "DejaVu Sans", Arial, sans-serif`;
      ctx.fillStyle = opts.titleColor || "#111111";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(opts.title, px0 + pw / 2, py0 - 4);
      ctx.restore();
    }

    // Axes background
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(px0, py0, pw, ph);

    ctx.save();
    ctx.beginPath();
    ctx.rect(px0, py0, pw, ph);
    ctx.clip();

    // 1. Occupancy grid (nearest-neighbor)
    const occImg = getCachedImage(occB64, renderAll);
    if (occImg && gridExtent) {
      const gx0 = xFn(gridExtent[0]);
      const gx1 = xFn(gridExtent[1]);
      const gy0 = yFn(gridExtent[3]);
      const gy1 = yFn(gridExtent[2]);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(occImg, gx0, gy0, gx1 - gx0, gy1 - gy0);
      ctx.imageSmoothingEnabled = true;
    }

    // Grid lines
    const xTicks = niceTicks(xmin, xmax, 7);
    const yTicks = niceTicks(ymin, ymax, 5);
    ctx.strokeStyle = "rgba(176,176,176,0.35)";
    ctx.lineWidth = 0.8;
    for (const xt of xTicks) {
      const gx = xFn(xt);
      ctx.beginPath(); ctx.moveTo(gx, py0); ctx.lineTo(gx, py0 + ph); ctx.stroke();
    }
    for (const yt of yTicks) {
      const gy = yFn(yt);
      ctx.beginPath(); ctx.moveTo(px0, gy); ctx.lineTo(px0 + pw, gy); ctx.stroke();
    }

    // 2. Ground-truth walls & obstacles
    if (initData.visual.show_track_outline && track) {
      ctx.save();
      ctx.strokeStyle = "#222222";
      ctx.globalAlpha = 0.65;
      ctx.lineWidth = opts.wallLw || 1.1;
      for (const poly of track.walls) {
        if (poly.length < 2) continue;
        ctx.beginPath();
        ctx.moveTo(xFn(poly[0][0]), yFn(poly[0][1]));
        for (let i = 1; i < poly.length; i++) ctx.lineTo(xFn(poly[i][0]), yFn(poly[i][1]));
        ctx.stroke();
      }
      if (track.cap) {
        ctx.globalAlpha = 0.75;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(xFn(track.cap[0][0]), yFn(track.cap[0][1]));
        ctx.lineTo(xFn(track.cap[1][0]), yFn(track.cap[1][1]));
        ctx.stroke();
      }
      ctx.restore();
      for (const [ox, oy, orad] of track.obstacles) {
        ctx.save();
        ctx.fillStyle = "#444444";
        ctx.strokeStyle = "#111111";
        ctx.globalAlpha = 0.85;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(xFn(ox), yFn(oy), orad * scale, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }

    // 3. SFC polygons
    const sfc = initData.sfc_styles;
    if (overlays) {
      drawPolygons(ctx, overlays.sfc_tail_polys, xFn, yFn, sfc.tail_face, sfc.tail_edge, 0.7, [4, 3]);
      drawPolygons(ctx, overlays.sfc_polys, xFn, yFn, sfc.face, sfc.edge, 0.8, null);
    }

    // 4. Visibility gradient sticks
    if (overlays && overlays.vis_grad) {
      drawPolyline(ctx, overlays.vis_grad[0], overlays.vis_grad[1], xFn, yFn, {
        color: "#32cd32", lw: 1.5,
      });
    }

    // 5. Track centerlines
    if (initData.visual.show_track_spline && track) {
      if (track.center && track.center.length > 1) {
        const cxs = track.center.map((p) => p[0]);
        const cys = track.center.map((p) => p[1]);
        drawPolyline(ctx, cxs, cys, xFn, yFn, { color: "#7b2cbf", lw: 1.1, alpha: 0.38, dash: [2, 2.5] });
      }
      for (const bc of (track.branch_centers || [])) {
        if (bc.length < 2) continue;
        drawPolyline(ctx, bc.map((p) => p[0]), bc.map((p) => p[1]), xFn, yFn, {
          color: "#9d4edd", lw: 1.0, alpha: 0.32, dash: [5, 3],
        });
      }
    }

    // 6. Local B-spline & projection link
    if (overlays) {
      drawPolyline(ctx, overlays.bspline[0], overlays.bspline[1], xFn, yFn, {
        color: "#00b4d8", lw: 1.4, alpha: 0.90, dash: [5, 3],
      });
      const pl = overlays.proj_link;
      if (pl && pl.length === 4) {
        drawPolyline(ctx, [pl[0], pl[1]], [pl[2], pl[3]], xFn, yFn, {
          color: "magenta", lw: 1.0, dash: [2, 2],
        });
      }
    }

    // 7. Car trails, horizons, contingency tails, failsafe trails, car bodies
    for (let i = 0; i < carFrames.length; i++) {
      const cf = carFrames[i];
      const sp = carSpecs[i];
      if (!cf || !cf.visible) continue;
      drawPolyline(ctx, cf.trail[0], cf.trail[1], xFn, yFn, { color: sp.trailColor, lw: sp.trailLw });
      drawMarkers(ctx, cf.trail[0], cf.trail[1], xFn, yFn, sp.trailColor, sp.trailMs);
      drawMarkers(ctx, cf.hz_dots[0], cf.hz_dots[1], xFn, yFn, sp.hzDotsColor, sp.hzDotsMs);
      if (cf.hz_hue[0].length > 0) {
        drawPolyline(ctx, cf.hz_hue[0], cf.hz_hue[1], xFn, yFn, { color: sp.hzHueColor, lw: sp.hzHueLw });
      }
      if (cf.hz_other[0].length > 0) {
        drawPolyline(ctx, cf.hz_other[0], cf.hz_other[1], xFn, yFn, { color: "#ff7f0e", lw: sp.hzSplitLw });
      }
      if (cf.hz_accel[0].length > 0) {
        drawPolyline(ctx, cf.hz_accel[0], cf.hz_accel[1], xFn, yFn, { color: "#ffd700", lw: sp.hzSplitLw });
      }
      if (cf.hz_brake[0].length > 0) {
        drawPolyline(ctx, cf.hz_brake[0], cf.hz_brake[1], xFn, yFn, { color: "#d62728", lw: sp.hzSplitLw });
      }
      if (cf.tail[0].length > 0) {
        drawPolyline(ctx, cf.tail[0], cf.tail[1], xFn, yFn, {
          color: sp.tailColor, lw: sp.tailLw, alpha: 0.90, dash: [5, 3],
        });
        drawMarkers(ctx, cf.tail[0], cf.tail[1], xFn, yFn, sp.tailColor, sp.tailMs, 0.90);
      }
      if (cf.fs_trail[0].length > 0) {
        drawPolyline(ctx, cf.fs_trail[0], cf.fs_trail[1], xFn, yFn, { color: "#ff0040", lw: 2.0 });
      }
      drawPolygons(ctx, [cf.car_poly], xFn, yFn, sp.carFc, "#000000", sp.carLw, null);
    }

    // 8. 3-circle footprint
    if (overlays && overlays.circles && overlays.circles.length > 0) {
      ctx.save();
      ctx.strokeStyle = "#17becf";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      for (const [cx, cy, rad] of overlays.circles) {
        ctx.beginPath();
        ctx.arc(xFn(cx), yFn(cy), rad * scale, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 9. LiDAR hits
    if (overlays && overlays.lidar_hits) {
      drawMarkers(ctx, overlays.lidar_hits[0], overlays.lidar_hits[1], xFn, yFn, "#ff1a1a", opts.lidarR || 1.7);
    }

    // Unready hatch (tiled mode)
    if (opts.unreadyHatch) {
      ctx.fillStyle = "rgba(224,224,224,0.55)";
      ctx.fillRect(px0, py0, pw, ph);
    }

    ctx.restore();

    // Axes border & ticks
    ctx.strokeStyle = "#000000";
    ctx.lineWidth = 0.9;
    ctx.strokeRect(px0, py0, pw, ph);

    const tickFont = opts.smallTicks ? 8.5 : 10;
    ctx.font = `${tickFont}px "DejaVu Sans", Arial, sans-serif`;
    ctx.fillStyle = "#111111";
    const xTicks2 = niceTicks(xmin, xmax, 7);
    const yTicks2 = niceTicks(ymin, ymax, 5);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const xt of xTicks2) {
      const gx = xFn(xt);
      ctx.beginPath(); ctx.moveTo(gx, py0 + ph); ctx.lineTo(gx, py0 + ph + 3.5); ctx.stroke();
      ctx.fillText(formatTick(xt), gx, py0 + ph + 5);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const yt of yTicks2) {
      const gy = yFn(yt);
      ctx.beginPath(); ctx.moveTo(px0 - 3.5, gy); ctx.lineTo(px0, gy); ctx.stroke();
      ctx.fillText(formatTick(yt), px0 - 5, gy);
    }
    if (opts.axisLabels) {
      ctx.font = `10.5px "DejaVu Sans", Arial, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("x [m]", px0 + pw / 2, py0 + ph + 19);
      ctx.save();
      ctx.translate(px0 - 36, py0 + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText("y [m]", 0, 0);
      ctx.restore();
    }
  }

  function renderMap() {
    if (!initData || !lastFrameData || lastFrameData.empty) return;
    const { ctx, w, h } = resizeCanvas(mapCanvas);
    ctx.clearRect(0, 0, w, h);

    if (initData.mode === "single") {
      const sh = initData.cars[0].shades;
      const legendItems = buildSingleLegendItems();
      const topPad = Math.ceil(legendItems.length / 4) * 14 + 18;
      const box = { x: 46, y: topPad, w: Math.max(40, w - 58), h: Math.max(40, h - topPad - 34) };
      const spec = {
        trailColor: play.hueMode ? sh.trail : "#1f77b4",
        trailLw: 1.0, trailMs: 1.3,
        hzDotsColor: "#000000", hzDotsMs: 1.8,
        hzHueColor: sh.horizon, hzHueLw: 1.6, hzSplitLw: 1.1,
        tailColor: play.hueMode ? sh.tail : "#9b59b6", tailLw: 1.4, tailMs: 1.8,
        carFc: play.hueMode ? sh.body : "#2ca02c", carLw: 1.2,
      };
      drawSingleMapSubrect(
        ctx, box, initData.cars[0].track, initData.cars[0].grid_extent,
        lastFrameData.occ_png, lastFrameData.overlays, [lastFrameData.car], [spec],
        {
          anchorTop: initData.visual.show_kamm_circle,
          legendItems, legendNcol: 4, legendFontSize: 8.8,
          axisLabels: true, wallLw: 1.1, lidarR: 1.7,
        }
      );
      return;
    }

    // Comparison mode
    if (lastFrameData.view_mode === "tiled" && lastFrameData.tiles) {
      const [nrows, ncols] = initData.tile_grid;
      const padL = 32, padT = 18, padR = 8, padB = 18, gapX = 24, gapY = 26;
      const cellW = (w - padL - padR - gapX * (ncols - 1)) / ncols;
      const cellH = (h - padT - padB - gapY * (nrows - 1)) / nrows;
      for (let i = 0; i < initData.n_cars; i++) {
        const r = Math.floor(i / ncols);
        const c = i % ncols;
        const box = { x: padL + c * (cellW + gapX), y: padT + r * (cellH + gapY), w: cellW, h: cellH };
        const sh = initData.cars[i].shades;
        const tile = lastFrameData.tiles[i];
        const spec = {
          trailColor: sh.trail, trailLw: 1.0, trailMs: 1.1,
          hzDotsColor: "#000000", hzDotsMs: 1.4,
          hzHueColor: sh.horizon, hzHueLw: 1.4, hzSplitLw: 1.0,
          tailColor: sh.tail, tailLw: 1.1, tailMs: 1.4,
          carFc: sh.body, carLw: 1.0,
        };
        drawSingleMapSubrect(
          ctx, box, initData.cars[i].track, initData.cars[i].grid_extent,
          tile.unready ? null : tile.occ_png,
          tile.unready ? null : tile.overlays,
          tile.unready ? [] : [tile.car],
          [spec],
          {
            title: `[${i + 1}] ${initData.cars[i].name}`,
            titleColor: initData.cars[i].color,
            smallTicks: true, axisLabels: false, wallLw: 0.9, lidarR: 1.3,
            unreadyHatch: tile.unready,
          }
        );
      }
      return;
    }

    // Overlay mode
    const legendItems = buildCompareLegendItems();
    const topPad = 34;
    const box = { x: 46, y: topPad, w: Math.max(40, w - 58), h: Math.max(40, h - topPad - 34) };
    const specs = initData.cars.map((c) => ({
      trailColor: c.shades.trail, trailLw: 1.2, trailMs: 1.2,
      hzDotsColor: c.shades.horizon, hzDotsMs: 1.6,
      hzHueColor: c.shades.horizon, hzHueLw: 1.6, hzSplitLw: 1.3,
      tailColor: c.shades.tail, tailLw: 1.2, tailMs: 1.5,
      carFc: c.shades.body, carLw: 1.1,
    }));
    const foc = lastFrameData.focus || 0;
    drawSingleMapSubrect(
      ctx, box, initData.cars[foc].track, initData.cars[foc].grid_extent,
      lastFrameData.occ_png, lastFrameData.overlays, lastFrameData.cars || [], specs,
      {
        legendItems, legendNcol: Math.min(initData.n_cars + 1, 4), legendFontSize: 9.2,
        axisLabels: true, wallLw: 1.1, lidarR: 1.6,
      }
    );
  }

  function renderKamm() {
    if (!initData || !initData.visual.show_kamm_circle || !lastFrameData || lastFrameData.empty) return;
    const { ctx, w, h } = resizeCanvas(kammCanvas);
    ctx.clearRect(0, 0, w, h);

    const aFric = initData.cars[0].a_fric;
    const lim = aFric * 1.25;
    const padL = 48, padT = 20, padR = 14, padB = 30;
    const side = Math.max(40, Math.min(w - padL - padR, h - padT - padB));
    const px0 = w - padR - side;
    const py0 = padT;
    const xFn = (x) => px0 + ((x + lim) / (2 * lim)) * side;
    const yFn = (y) => py0 + side - ((y + lim) / (2 * lim)) * side;

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(px0, py0, side, side);

    const ticks = niceTicks(-lim, lim, 5);
    ctx.strokeStyle = "rgba(176,176,176,0.35)";
    ctx.lineWidth = 0.8;
    for (const t of ticks) {
      const gx = xFn(t), gy = yFn(t);
      ctx.beginPath(); ctx.moveTo(gx, py0); ctx.lineTo(gx, py0 + side); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(px0, gy); ctx.lineTo(px0 + side, gy); ctx.stroke();
    }
    ctx.strokeStyle = "rgba(0,0,0,0.4)";
    ctx.lineWidth = 0.7;
    ctx.beginPath(); ctx.moveTo(px0, yFn(0)); ctx.lineTo(px0 + side, yFn(0)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(xFn(0), py0); ctx.lineTo(xFn(0), py0 + side); ctx.stroke();

    // Friction circle
    ctx.save();
    ctx.strokeStyle = "red";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.arc(xFn(0), yFn(0), (aFric / (2 * lim)) * side, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    if (telemetryData && !telemetryData.empty && telemetryData.a_lat.length > 0) {
      drawPolyline(ctx, telemetryData.a_lat, telemetryData.a_long, xFn, yFn, {
        color: "#d3d3d3", lw: 0.9, alpha: 0.75,
      });
    }
    if (lastFrameData.kamm) {
      drawPolyline(ctx, lastFrameData.kamm.trail_x, lastFrameData.kamm.trail_y, xFn, yFn, {
        color: "#1f77b4", lw: 1.5,
      });
      drawMarkers(ctx, [lastFrameData.kamm.dot[0]], [lastFrameData.kamm.dot[1]], xFn, yFn, "#d62728", 4.0);
    }

    ctx.strokeStyle = "#000000";
    ctx.lineWidth = 0.9;
    ctx.strokeRect(px0, py0, side, side);

    ctx.font = `10.5px "DejaVu Sans", Arial, sans-serif`;
    ctx.fillStyle = "#111111";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("Kamm's Circle (G-G)", px0 + side / 2, py0 - 4);
    ctx.textBaseline = "top";
    ctx.fillText("a_lat [m/s²]", px0 + side / 2, py0 + side + 15);
    ctx.save();
    ctx.translate(px0 - 34, py0 + side / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "bottom";
    ctx.fillText("a_long [m/s²]", 0, 0);
    ctx.restore();

    ctx.font = `9px "DejaVu Sans", Arial, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of ticks) ctx.fillText(formatTick(t), xFn(t), py0 + side + 3);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const t of ticks) ctx.fillText(formatTick(t), px0 - 4, yFn(t));

    drawLegendBox(ctx, [{ kind: "line", color: "red", lw: 1.6, dash: [5, 3], label: `mu*g = ${aFric.toFixed(1)}` }],
      px0 + side - 4, py0 + 4, { align: "upper-right", ncol: 1, fontSize: 9.0, alpha: 0.88 });
  }

  function drawTelemetryPanel(key, cfgPanel) {
    const canvas = telCanvases[key];
    const { ctx, w, h } = resizeCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 48, padR = 10, padT = 6;
    const padB = cfgPanel.showXAxis ? 30 : 6;
    const pw = Math.max(20, w - padL - padR);
    const ph = Math.max(20, h - padT - padB);
    const px0 = padL, py0 = padT;
    telPlotBoxes[key] = { px0, py0, pw, ph, xmax: initData.max_t_end };

    const xmax = initData.max_t_end;
    const ymin = cfgPanel.ymin;
    const ymax = cfgPanel.ymax;
    const xFn = (x) => px0 + (x / xmax) * pw;
    const yFn = (y) => py0 + ph - ((y - ymin) / (ymax - ymin)) * ph;

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(px0, py0, pw, ph);

    const xTicks = niceTicks(0, xmax, 6);
    const yTicks = niceTicks(ymin, ymax, 4);
    ctx.strokeStyle = "rgba(176,176,176,0.38)";
    ctx.lineWidth = 0.8;
    for (const xt of xTicks) {
      const gx = xFn(xt);
      ctx.beginPath(); ctx.moveTo(gx, py0); ctx.lineTo(gx, py0 + ph); ctx.stroke();
    }
    for (const yt of yTicks) {
      const gy = yFn(yt);
      ctx.beginPath(); ctx.moveTo(px0, gy); ctx.lineTo(px0 + pw, gy); ctx.stroke();
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(px0, py0, pw, ph);
    ctx.clip();

    // Horizontal reference lines
    for (const hl of (cfgPanel.hlines || [])) {
      const gy = yFn(hl.y);
      ctx.save();
      ctx.strokeStyle = hl.color;
      ctx.lineWidth = hl.lw;
      if (hl.dash) ctx.setLineDash(hl.dash);
      ctx.beginPath(); ctx.moveTo(px0, gy); ctx.lineTo(px0 + pw, gy); ctx.stroke();
      ctx.restore();
    }

    // Custom body renderer
    cfgPanel.drawBody(ctx, xFn, yFn, px0, py0, pw, ph);

    // Time cursor
    if (lastFrameData && !lastFrameData.empty) {
      const cx = xFn(lastFrameData.t_now);
      ctx.strokeStyle = "red";
      ctx.lineWidth = 0.6 * initData.visual.graph_line_width;
      ctx.beginPath(); ctx.moveTo(cx, py0); ctx.lineTo(cx, py0 + ph); ctx.stroke();
    }

    ctx.restore();

    // Legend
    if (cfgPanel.legend && cfgPanel.legend.items.length > 0) {
      const lg = cfgPanel.legend;
      const ax = lg.align === "upper-right" ? px0 + pw - 4 : px0 + pw - 4;
      const ay = lg.align === "upper-right" ? py0 + 4 : py0 + ph - 4;
      drawLegendBox(ctx, lg.items, ax, ay, {
        align: lg.align, ncol: lg.ncol || 1, fontSize: lg.fontSize || 8.6, alpha: 0.88,
      });
    }

    // Border & ticks
    ctx.strokeStyle = "#000000";
    ctx.lineWidth = 0.85;
    ctx.strokeRect(px0, py0, pw, ph);

    ctx.font = `9.5px "DejaVu Sans", Arial, sans-serif`;
    ctx.fillStyle = "#111111";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const yt of yTicks) {
      const gy = yFn(yt);
      ctx.beginPath(); ctx.moveTo(px0 - 3, gy); ctx.lineTo(px0, gy); ctx.stroke();
      ctx.fillText(formatTick(yt), px0 - 5, gy);
    }
    if (cfgPanel.showXAxis) {
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const xt of xTicks) {
        const gx = xFn(xt);
        ctx.beginPath(); ctx.moveTo(gx, py0 + ph); ctx.lineTo(gx, py0 + ph + 3); ctx.stroke();
        ctx.fillText(formatTick(xt), gx, py0 + ph + 4);
      }
      ctx.font = `10.5px "DejaVu Sans", Arial, sans-serif`;
      ctx.fillText("Time [s]", px0 + pw / 2, py0 + ph + 16);
    } else {
      for (const xt of xTicks) {
        const gx = xFn(xt);
        ctx.beginPath(); ctx.moveTo(gx, py0 + ph); ctx.lineTo(gx, py0 + ph + 2.5); ctx.stroke();
      }
    }

    ctx.save();
    ctx.font = `10px "DejaVu Sans", Arial, sans-serif`;
    ctx.translate(12, py0 + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(cfgPanel.ylabel, 0, 0);
    ctx.restore();
  }

  function renderTelemetry() {
    if (!initData) return;
    const lwS = initData.visual.graph_line_width * 1.333;
    const td = telemetryData;
    const dtMsRef = initData.cars[0].dt_ms;
    const peakMs = (td && !td.empty && td.peak_ms) ? td.peak_ms : 0;
    const profYmax = Math.max(dtMsRef * 1.15, peakMs > 0.95 * dtMsRef * 1.15 ? peakMs * 1.15 : dtMsRef * 1.15);

    if (initData.mode === "single") {
      const c0 = initData.cars[0];
      drawTelemetryPanel("v", {
        ymin: -0.5, ymax: c0.max_speed * 1.10, ylabel: "Vel [m/s]", showXAxis: false,
        hlines: [{ y: c0.max_speed, color: "red", lw: 0.5 * lwS, dash: [2, 2] }],
        legend: {
          align: "lower-right", ncol: 3, fontSize: 8.6,
          items: [
            { kind: "line", color: "#1f77b4", lw: 1.2, label: "v" },
            { kind: "line", color: "#ff7f0e", lw: 1.0, dash: [4, 2], label: "v_theta" },
            { kind: "line", color: "#b22222", lw: 1.0, dash: [4, 2, 1, 2], label: "v_cap(0)" },
          ],
        },
        drawBody: (ctx, xFn, yFn) => {
          if (!td || td.empty) return;
          drawPolyline(ctx, td.ts, td.v, xFn, yFn, { color: "#1f77b4", lw: 0.85 * lwS });
          drawPolyline(ctx, td.ts, td.v_theta, xFn, yFn, { color: "#ff7f0e", lw: 0.7 * lwS, dash: [4, 2] });
          drawPolyline(ctx, td.ts, td.vcap_0, xFn, yFn, { color: "#b22222", lw: 0.75 * lwS, dash: [5, 2, 1.5, 2] });
        },
      });

      drawTelemetryPanel("a", {
        ymin: c0.max_brake * 1.15, ymax: c0.max_accel * 1.15, ylabel: "Accel [m/s²]", showXAxis: false,
        hlines: [
          { y: 0.0, color: "gray", lw: 0.5 * lwS, dash: [2, 2] },
          { y: c0.max_brake, color: "red", lw: 0.5 * lwS, dash: [2, 2] },
        ],
        legend: {
          align: "lower-right", ncol: 2, fontSize: 8.4,
          items: [
            { kind: "line", color: "#ff7f0e", lw: 1.2, label: "a: other" },
            { kind: "line", color: "#ffd700", lw: 1.2, label: "a: fric+accel" },
            { kind: "line", color: "#d62728", lw: 1.2, label: "a: fric+brake" },
            { kind: "line", color: "purple", lw: 1.0, dash: [4, 2], label: "power limit" },
          ],
        },
        drawBody: (ctx, xFn, yFn) => {
          if (!td || td.empty) return;
          drawPolyline(ctx, td.ts, td.power, xFn, yFn, { color: "purple", lw: 0.6 * lwS, dash: [4, 2] });
          drawPolyline(ctx, td.a_other[0], td.a_other[1], xFn, yFn, { color: "#ff7f0e", lw: 0.9 * lwS });
          drawPolyline(ctx, td.a_accel[0], td.a_accel[1], xFn, yFn, { color: "#ffd700", lw: 0.9 * lwS });
          drawPolyline(ctx, td.a_brake[0], td.a_brake[1], xFn, yFn, { color: "#d62728", lw: 0.9 * lwS });
        },
      });

      drawTelemetryPanel("delta", {
        ymin: -c0.max_steer_deg * 1.15, ymax: c0.max_steer_deg * 1.15, ylabel: "Steer [deg]", showXAxis: false,
        hlines: [
          { y: 0.0, color: "gray", lw: 0.5 * lwS, dash: [2, 2] },
          { y: c0.max_steer_deg, color: "red", lw: 0.5 * lwS, dash: [2, 2] },
          { y: -c0.max_steer_deg, color: "red", lw: 0.5 * lwS, dash: [2, 2] },
        ],
        drawBody: (ctx, xFn, yFn) => {
          if (!td || td.empty) return;
          drawPolyline(ctx, td.ts, td.steer_deg, xFn, yFn, { color: "#2ca02c", lw: 0.85 * lwS });
        },
      });

      drawTelemetryPanel("prof", {
        ymin: 0.0, ymax: profYmax, ylabel: "Compute [ms]", showXAxis: true,
        hlines: [{ y: dtMsRef, color: "red", lw: 0.6 * lwS, dash: [2, 2] }],
        legend: {
          align: "upper-right", ncol: 3, fontSize: 8.0,
          items: [
            { kind: "patch", fill: "#1f77b4", stroke: "#1f77b4", label: "MPC" },
            { kind: "patch", fill: "#ff7f0e", stroke: "#ff7f0e", label: "LiDAR" },
            { kind: "patch", fill: "#2ca02c", stroke: "#2ca02c", label: "Grid" },
            { kind: "patch", fill: "#9467bd", stroke: "#9467bd", label: "Plan/SFC" },
            { kind: "patch", fill: "#7f7f7f", stroke: "#7f7f7f", label: "Other" },
            { kind: "line", color: "red", lw: 1.0, dash: [2, 2], label: `dt (${dtMsRef.toFixed(0)} ms)` },
          ],
        },
        drawBody: (ctx, xFn, yFn) => {
          if (!td || td.empty) return;
          const bw = Math.max(1.0, (c0.dt / initData.max_t_end) * telPlotBoxes.prof.pw);
          const layers = [
            { arr: td.solve_ms, color: "#1f77b4" },
            { arr: td.lidar_ms, color: "#ff7f0e" },
            { arr: td.grid_ms, color: "#2ca02c" },
            { arr: td.planner_ms, color: "#9467bd" },
            { arr: td.other_ms, color: "#7f7f7f" },
          ];
          const base = new Array(td.ts.length).fill(0);
          for (const lay of layers) {
            ctx.fillStyle = lay.color;
            for (let i = 0; i < td.ts.length; i++) {
              const v0 = base[i];
              const v1 = v0 + (lay.arr[i] || 0);
              base[i] = v1;
              if (v1 <= v0) continue;
              const bx = xFn(td.ts[i]) - bw / 2;
              const by1 = yFn(v1);
              const by0 = yFn(v0);
              ctx.fillRect(bx, by1, bw, Math.max(0.5, by0 - by1));
            }
          }
        },
      });
      return;
    }

    // Comparison mode telemetry
    const foc = play.focus;
    drawTelemetryPanel("v", {
      ymin: -0.5, ymax: initData.max_speed_all * 1.10, ylabel: "Vel [m/s]", showXAxis: false,
      hlines: [{ y: initData.max_speed_all, color: "red", lw: 0.5 * lwS, dash: [2, 2] }],
      legend: {
        align: "lower-right", ncol: 1, fontSize: 8.4,
        items: [{ kind: "line", color: "#555555", lw: 0.9, dash: [4, 2], label: "v_theta (focus)" }],
      },
      drawBody: (ctx, xFn, yFn) => {
        if (!td || td.empty) return;
        for (let i = 0; i < initData.n_cars; i++) {
          const isFoc = i === foc;
          drawPolyline(ctx, td.series[i].ts, td.series[i].v, xFn, yFn, {
            color: initData.cars[i].color, lw: (isFoc ? 1.0 : 0.55) * lwS, alpha: isFoc ? 1.0 : 0.72,
          });
        }
        drawPolyline(ctx, td.focus_extra.ts, td.focus_extra.v_theta, xFn, yFn, {
          color: "#555555", lw: 0.55 * lwS, alpha: 0.8, dash: [4, 2],
        });
      },
    });

    drawTelemetryPanel("a", {
      ymin: initData.min_brake_all * 1.15, ymax: initData.max_accel_all * 1.15, ylabel: "Accel [m/s²]", showXAxis: false,
      hlines: [
        { y: 0.0, color: "gray", lw: 0.5 * lwS, dash: [2, 2] },
        { y: initData.min_brake_all, color: "red", lw: 0.5 * lwS, dash: [2, 2] },
      ],
      legend: {
        align: "lower-right", ncol: 1, fontSize: 8.2,
        items: [{ kind: "line", color: "purple", lw: 0.9, dash: [4, 2], label: "power (focus)" }],
      },
      drawBody: (ctx, xFn, yFn) => {
        if (!td || td.empty) return;
        for (let i = 0; i < initData.n_cars; i++) {
          const isFoc = i === foc;
          drawPolyline(ctx, td.series[i].ts, td.series[i].a_long, xFn, yFn, {
            color: initData.cars[i].color, lw: (isFoc ? 1.0 : 0.55) * lwS, alpha: isFoc ? 1.0 : 0.72,
          });
        }
        drawPolyline(ctx, td.focus_extra.ts, td.focus_extra.power, xFn, yFn, {
          color: "purple", lw: 0.5 * lwS, alpha: 0.8, dash: [4, 2],
        });
      },
    });

    drawTelemetryPanel("delta", {
      ymin: -initData.max_steer_deg_all * 1.15, ymax: initData.max_steer_deg_all * 1.15,
      ylabel: "Steer [deg]", showXAxis: false,
      hlines: [
        { y: 0.0, color: "gray", lw: 0.5 * lwS, dash: [2, 2] },
        { y: initData.max_steer_deg_all, color: "red", lw: 0.5 * lwS, dash: [2, 2] },
        { y: -initData.max_steer_deg_all, color: "red", lw: 0.5 * lwS, dash: [2, 2] },
      ],
      drawBody: (ctx, xFn, yFn) => {
        if (!td || td.empty) return;
        for (let i = 0; i < initData.n_cars; i++) {
          const isFoc = i === foc;
          drawPolyline(ctx, td.series[i].ts, td.series[i].steer_deg, xFn, yFn, {
            color: initData.cars[i].color, lw: (isFoc ? 1.0 : 0.55) * lwS, alpha: isFoc ? 1.0 : 0.72,
          });
        }
      },
    });

    drawTelemetryPanel("prof", {
      ymin: 0.0, ymax: profYmax, ylabel: "Compute [ms]", showXAxis: true,
      hlines: [{ y: dtMsRef, color: "red", lw: 0.6 * lwS, dash: [2, 2] }],
      legend: {
        align: "upper-right", ncol: 1, fontSize: 8.2,
        items: [{ kind: "line", color: "red", lw: 1.0, dash: [2, 2], label: `dt (${dtMsRef.toFixed(0)} ms)` }],
      },
      drawBody: (ctx, xFn, yFn) => {
        if (!td || td.empty) return;
        for (let i = 0; i < initData.n_cars; i++) {
          const isFoc = i === foc;
          drawPolyline(ctx, td.series[i].ts, td.series[i].solve_ms, xFn, yFn, {
            color: initData.cars[i].color, lw: (isFoc ? 1.0 : 0.55) * lwS, alpha: isFoc ? 1.0 : 0.72,
          });
        }
      },
    });
  }

  function renderAll() {
    if (lastFrameData && lastFrameData.hud !== undefined) {
      hudEl.textContent = lastFrameData.hud;
    }
    renderMap();
    renderKamm();
    renderTelemetry();
  }

  function styleCompareControls(unreadyFlags) {
    if (!initData || initData.mode !== "compare") return;
    if (modeBtn) {
      modeBtn.textContent = play.viewMode === "overlay" ? "Overlay" : "Separate";
    }
    for (let i = 0; i < focusBtns.length; i++) {
      const btn = focusBtns[i];
      const isFoc = i === play.focus;
      const col = initData.cars[i].color;
      const sh = initData.cars[i].shades;
      btn.style.backgroundColor = sh.tint;
      btn.style.color = isFoc ? col : sh.trail;
      btn.style.fontWeight = isFoc ? "bold" : "normal";
      btn.style.border = isFoc ? `2.2px solid ${col}` : "1px solid #adb5bd";
      const isUnready = unreadyFlags ? !!unreadyFlags[i] : false;
      btn.classList.toggle("unready", isUnready);
      const sp = btn.querySelector("span");
      if (sp) sp.style.backgroundColor = isUnready ? sh.tint : "transparent";
    }
  }

  function buildCompareUI() {
    compareBar.style.display = "flex";
    compareBar.innerHTML = "";

    modeBtn = document.createElement("button");
    modeBtn.className = "cmp-btn";
    modeBtn.style.flex = "0.62";
    modeBtn.disabled = !initData.visual.enable_tiled_view;
    modeBtn.addEventListener("click", () => {
      if (!initData.visual.enable_tiled_view) return;
      play.viewMode = play.viewMode === "overlay" ? "tiled" : "overlay";
      styleCompareControls(lastFrameData ? lastFrameData.unready_flags : null);
      fetchFrame(true);
    });
    compareBar.appendChild(modeBtn);

    focusBtns = [];
    for (let i = 0; i < initData.n_cars; i++) {
      const btn = document.createElement("button");
      btn.className = "cmp-btn";
      btn.style.flex = "1.0";
      const span = document.createElement("span");
      span.textContent = `${i + 1}: ${initData.cars[i].name}`;
      btn.appendChild(span);
      btn.addEventListener("click", () => {
        play.focus = i;
        styleCompareControls(lastFrameData ? lastFrameData.unready_flags : null);
        fetchTelemetry().then(() => fetchFrame(true));
      });
      compareBar.appendChild(btn);
      focusBtns.push(btn);
    }

    trailInput = document.createElement("input");
    trailInput.id = "trail-input";
    trailInput.type = "text";
    trailInput.style.flex = "0.95";
    trailInput.placeholder = "Trail: all (∞)";
    const commitTrail = () => {
      const s = trailInput.value.trim();
      if (!s) {
        play.trailSteps = null;
      } else {
        const v = parseInt(s, 10);
        if (!Number.isNaN(v) && v >= 0) play.trailSteps = v;
      }
      fetchFrame(true);
    };
    trailInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        commitTrail();
        trailInput.blur();
      }
    });
    trailInput.addEventListener("blur", commitTrail);
    compareBar.appendChild(trailInput);

    // Consolidated car legend strip on right column
    carLegendStrip.style.display = "flex";
    carLegendStrip.innerHTML = "";
    for (let i = 0; i < initData.n_cars; i++) {
      const item = document.createElement("span");
      item.className = "car-leg-item";
      const sw = document.createElement("span");
      sw.className = "car-leg-swatch";
      sw.style.backgroundColor = initData.cars[i].color;
      const lbl = document.createElement("span");
      lbl.textContent = initData.cars[i].name;
      item.appendChild(sw);
      item.appendChild(lbl);
      carLegendStrip.appendChild(item);
    }
    styleCompareControls(null);
  }

  async function fetchTelemetry() {
    const resp = await fetch(`/api/telemetry?focus=${play.focus}`);
    telemetryData = await resp.json();
    play.lastReadys = telemetryData.readys ? [...telemetryData.readys] : [];
    play.lastFocusTelemetry = play.focus;
  }

  async function fetchFrame(force) {
    if (play.fetching && !force) return;
    play.fetching = true;
    try {
      const trailParam = play.trailSteps === null ? "all" : String(play.trailSteps);
      const url = `/api/frame?frame=${play.frame}&focus=${play.focus}&trail=${trailParam}&view=${play.viewMode}&hue=${play.hueMode ? 1 : 0}&paused=${play.paused ? 1 : 0}`;
      const resp = await fetch(url);
      const data = await resp.json();
      lastFrameData = data;

      const readys = data.readys || [];
      const readysChanged = readys.length !== play.lastReadys.length || readys.some((v, idx) => v !== play.lastReadys[idx]);
      if (readysChanged || play.lastFocusTelemetry !== play.focus) {
        await fetchTelemetry();
      }
      if (initData.mode === "compare") {
        styleCompareControls(data.unready_flags);
      }
      renderAll();

      if (!play.paused && !data.empty) {
        const focReady = readys[play.focus] || 0;
        const f = data.frame || 0;
        if (f < focReady - 1) {
          play.frame = f + 1;
        } else if (data.dones && data.dones[play.focus] && focReady > 0) {
          play.frame = 0;
        }
      }
    } finally {
      play.fetching = false;
    }
  }

  // Timeline scrubbing across all 4 telemetry canvases
  const scrub = { active: false, wasPaused: false, key: null };
  function scrubFromEvent(key, ev) {
    const box = telPlotBoxes[key];
    if (!box || !initData || !lastFrameData) return;
    const rect = telCanvases[key].getBoundingClientRect();
    const xPx = ev.clientX - rect.left;
    const frac = Math.max(0, Math.min(1, (xPx - box.px0) / box.pw));
    const tVal = frac * box.xmax;
    const dtFoc = initData.cars[play.focus].dt;
    const nReady = (lastFrameData.readys && lastFrameData.readys[play.focus]) || 0;
    if (nReady <= 0) return;
    play.frame = Math.max(0, Math.min(nReady - 1, Math.round(tVal / dtFoc)));
    fetchFrame(true);
  }
  for (const key of Object.keys(telCanvases)) {
    telCanvases[key].addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;
      scrub.active = true;
      scrub.wasPaused = play.paused;
      scrub.key = key;
      play.paused = true;
      scrubFromEvent(key, ev);
    });
  }
  window.addEventListener("mousemove", (ev) => {
    if (!scrub.active || !scrub.key) return;
    scrubFromEvent(scrub.key, ev);
  });
  window.addEventListener("mouseup", () => {
    if (!scrub.active) return;
    scrub.active = false;
    scrub.key = null;
    play.paused = scrub.wasPaused;
    fetchFrame(true);
  });

  // Keyboard controls matching visualize.py
  window.addEventListener("keydown", (ev) => {
    if (document.activeElement === trailInput) return;
    if (!initData || !lastFrameData) return;
    const nReady = (lastFrameData.readys && lastFrameData.readys[play.focus]) || 0;
    if (ev.key === " ") {
      ev.preventDefault();
      play.paused = !play.paused;
      fetchFrame(true);
    } else if (ev.key === "ArrowRight" && nReady > 0) {
      play.frame = Math.min(play.frame + 10, nReady - 1);
      fetchFrame(true);
    } else if (ev.key === "ArrowLeft" && nReady > 0) {
      play.frame = Math.max(play.frame - 10, 0);
      fetchFrame(true);
    } else if (ev.key === "c") {
      play.hueMode = !play.hueMode;
      fetchFrame(true);
    } else if (initData.mode === "compare") {
      if (ev.key === "Tab") {
        ev.preventDefault();
        play.focus = (play.focus + 1) % initData.n_cars;
        styleCompareControls(lastFrameData.unready_flags);
        fetchTelemetry().then(() => fetchFrame(true));
      } else if (ev.key === "m" && initData.visual.enable_tiled_view) {
        play.viewMode = play.viewMode === "overlay" ? "tiled" : "overlay";
        styleCompareControls(lastFrameData.unready_flags);
        fetchFrame(true);
      } else if (/^[1-9]$/.test(ev.key)) {
        const idx = parseInt(ev.key, 10) - 1;
        if (idx < initData.n_cars) {
          play.focus = idx;
          styleCompareControls(lastFrameData.unready_flags);
          fetchTelemetry().then(() => fetchFrame(true));
        }
      }
    }
  });

  window.addEventListener("resize", renderAll);

  async function boot() {
    const resp = await fetch("/api/init");
    initData = await resp.json();
    document.title = initData.title;
    play.frame = initData.visual.start_frame || 0;
    play.paused = !!initData.visual.start_paused;
    play.viewMode = initData.visual.view_mode || "overlay";
    play.hueMode = !!initData.visual.match_car_color;

    if (initData.mode === "single" && initData.visual.show_kamm_circle) {
      kammArea.style.display = "block";
    }
    if (initData.mode === "compare") {
      buildCompareUI();
    }

    await fetchTelemetry();
    await fetchFrame(true);
    window.__vizReady = true;
    setInterval(() => {
      if (!play.paused || (lastFrameData && !lastFrameData.all_done)) {
        fetchFrame(false);
      }
    }, initData.dt_ms || 200);
  }

  boot();
})();
</script>
</body>
</html>
"""


def _parse_int_param(
    qs: dict[str, list[str]],
    name: str,
    default: int,
    *,
    min_value: int | None = None,
) -> int:
    raw = qs.get(name, [str(default)])[0]
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Query parameter '{name}' must be an integer, got {raw!r}.") from exc
    if min_value is not None and val < min_value:
        raise ValueError(f"Query parameter '{name}' must be >= {min_value}, got {val}.")
    return val


def _make_handler(session: _WebVizSession):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bad_request(self, message: str) -> None:
            body = json.dumps({"error": message}).encode("utf-8")
            self._send_bytes(body, "application/json", status=HTTPStatus.BAD_REQUEST)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send_bytes(_DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/init":
                payload = json.dumps(session.get_init_payload()).encode("utf-8")
                self._send_bytes(payload, "application/json")
                return
            if parsed.path == "/api/telemetry":
                try:
                    focus = _parse_int_param(qs, "focus", 0)
                except ValueError as exc:
                    self._send_bad_request(str(exc))
                    return
                payload = json.dumps(session.get_telemetry_payload(focus=focus)).encode("utf-8")
                self._send_bytes(payload, "application/json")
                return
            if parsed.path == "/api/frame":
                try:
                    frame = _parse_int_param(qs, "frame", 0)
                    focus = _parse_int_param(qs, "focus", 0)
                    trail_raw = qs.get("trail", ["all"])[0]
                    trail_steps = (
                        None
                        if trail_raw in ("all", "")
                        else _parse_int_param(qs, "trail", 0, min_value=0)
                    )
                except ValueError as exc:
                    self._send_bad_request(str(exc))
                    return
                view_mode = qs.get("view", ["overlay"])[0]
                hue_mode = qs.get("hue", ["0"])[0] == "1"
                paused = qs.get("paused", ["0"])[0] == "1"
                payload = json.dumps(
                    session.get_frame_payload(
                        frame=frame,
                        focus=focus,
                        trail_steps=trail_steps,
                        view_mode=view_mode,
                        hue_mode=hue_mode,
                        paused=paused,
                    )
                ).encode("utf-8")
                self._send_bytes(payload, "application/json")
                return
            self._send_bytes(b"Not Found", "text/plain", status=HTTPStatus.NOT_FOUND)

    return _Handler


def _serve_session(
    session: _WebVizSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    open_browser: bool = True,
    on_stop_fn=None,
) -> None:
    server = ThreadingHTTPServer((host, port), _make_handler(session))
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"[WebViz] Serving Stage 8 dashboard at {url} (Press Ctrl+C to stop)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    def _handle_sigint(_sig, _frame):
        if on_stop_fn is not None:
            on_stop_fn()
        threading.Thread(target=server.shutdown, daemon=True).start()

    prev_sigint = None
    try:
        prev_sigint = signal.signal(signal.SIGINT, _handle_sigint)
    except ValueError:
        pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if on_stop_fn is not None:
            on_stop_fn()
    finally:
        server.server_close()
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)


def serve_results(
    source: dict | LiveSimBuffer,
    *,
    show_kamm_circle: bool | None = None,
    match_car_color: bool | None = None,
    visual: VisualConfig | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    open_browser: bool = True,
    start_frame: int = 0,
    start_paused: bool = False,
) -> None:
    meta = extract_source_meta(source)
    vis_cfg = visual if visual is not None else meta.cfg.visual_config()
    show_kamm = vis_cfg.show_kamm_circle if show_kamm_circle is None else bool(show_kamm_circle)
    hue_on = vis_cfg.match_path_color_to_car if match_car_color is None else bool(match_car_color)
    session = _WebVizSession(
        [source],
        mode="single",
        visual=vis_cfg,
        match_car_color=hue_on,
        show_kamm_circle=show_kamm,
        start_frame=start_frame,
        start_paused=start_paused,
    )
    on_stop = source.request_stop if meta.is_live else None
    _serve_session(session, host=host, port=port, open_browser=open_browser, on_stop_fn=on_stop)


def serve_comparison(
    sources: list[dict | LiveSimBuffer],
    *,
    view_mode: str = "overlay",
    match_car_color: bool = True,
    enable_tiled_view: bool | None = None,
    visual: VisualConfig | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    open_browser: bool = True,
    start_frame: int = 0,
    start_paused: bool = False,
) -> None:
    if len(sources) < 2:
        raise ValueError("serve_comparison requires at least 2 simulation sources.")
    metas = [extract_source_meta(s) for s in sources]
    vis_cfg = visual if visual is not None else metas[0].cfg.visual_config()
    tiled_enabled = bool(vis_cfg.enable_tiled_view) if enable_tiled_view is None else bool(enable_tiled_view)
    session = _WebVizSession(
        sources,
        mode="compare",
        visual=vis_cfg,
        view_mode=view_mode,
        match_car_color=match_car_color,
        enable_tiled_view=tiled_enabled,
        start_frame=start_frame,
        start_paused=start_paused,
    )

    def _stop_all():
        for s, m in zip(sources, metas):
            if m.is_live:
                s.request_stop()

    _serve_session(session, host=host, port=port, open_browser=open_browser, on_stop_fn=_stop_all)


def _print_comparison_summary(results: list[dict]) -> None:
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


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 8 Localhost Web Zero-Rebuild MPCC Visualizer")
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
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind localhost server (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port for localhost web visualizer (default: 8080)")
    parser.add_argument("--no-open", action="store_true", help="Do not automatically open the URL in a browser")
    parser.add_argument("--start-frame", type=int, default=0, help="Initial playback frame index")
    parser.add_argument("--paused", action="store_true", help="Start playback paused at --start-frame")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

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

    if args.compare:
        if len(args.compare) < 2:
            parser.error("--compare requires at least 2 .npz checkpoint paths.")
        comp_sources = [_checkpoint_to_source_dict(load_checkpoint(p)) for p in args.compare]
        serve_comparison(
            comp_sources,
            view_mode=args.view_mode,
            match_car_color=True if args.view_mode == "overlay" else visual.match_path_color_to_car,
            enable_tiled_view=visual.enable_tiled_view,
            visual=visual,
            host=args.host,
            port=args.port,
            open_browser=not args.no_open,
            start_frame=args.start_frame,
            start_paused=args.paused,
        )
        _print_comparison_summary(comp_sources)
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
            serve_comparison(
                bufs,
                view_mode=args.view_mode,
                match_car_color=True if args.view_mode == "overlay" else visual.match_path_color_to_car,
                enable_tiled_view=visual.enable_tiled_view,
                visual=visual,
                host=args.host,
                port=args.port,
                open_browser=not args.no_open,
                start_frame=args.start_frame,
                start_paused=args.paused,
            )
        except KeyboardInterrupt:
            print("\nInterrupted by user; saving checkpoints...")
        finally:
            for b in bufs:
                b.request_stop()
            for w in workers:
                w.join(timeout=5.0)
        _print_comparison_summary([b.to_dict() for b in bufs])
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
        serve_results(
            buf,
            show_kamm_circle=visual.show_kamm_circle,
            match_car_color=True if args.match_car_color else None,
            visual=visual,
            host=args.host,
            port=args.port,
            open_browser=not args.no_open,
            start_frame=args.start_frame,
            start_paused=args.paused,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user; saving checkpoint...")
    finally:
        if worker is not None:
            buf.request_stop()
            worker.join(timeout=5.0)

    res = buf.to_dict()
    if len(res["time"]) > 0:
        a_tot = np.hypot(res["controls"][:, 0], res["a_lat"])
        laps = res["progress"][-1] / res["track_length"]
        n_col = int(np.sum(res["collisions"]))
        print(
            f"Stopped/Done ({res['cfg'].track_type}, {len(res['time'])}/{buf.n_steps} steps). "
            f"Dist: {res['progress'][-1]:.1f} m ({laps:.2f} laps) | "
            f"Mapped free: {res['mapped_free_area'][-1]:.1f} m^2 | "
            f"Min 3-circle clr: {np.min(res['min_clearance']):+.3f} m (col={n_col}) | "
            f"Peak |a|: {np.max(a_tot):.2f}/{res['cfg'].mu * res['cfg'].g:.2f} m/s^2 | "
            f"Mean solve: {np.mean(res['solve_times_ms']):.2f} ms | "
            f"Mean plan/SFC: {np.mean(res['planner_times_ms']):.2f} ms"
        )


if __name__ == "__main__":
    main()
