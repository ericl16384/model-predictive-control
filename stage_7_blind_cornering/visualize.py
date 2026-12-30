"""
Stage 7 Visualization: Live-Streaming & Playback 2D Track + Conservative Wedge-Rasterized
Log-Odds Occupancy Grid + Per-Knot Oriented-Rectangle SFCs + Local Min-Curvature B-Spline +
Active Perception Visibility Gradient + Current LiDAR Hits + 3-Circle Footprint +
Color-Coded MPCC Horizon, 4-Panel Telemetry (Velocity + v_cap(theta_0), Color-Coded Acceleration,
Steering, Stacked Compute-Time Profiler incl. Plan/SFC), and optional Kamm's Circle.
Depends on `config.py`, `world.py`, `sim.py`, and `save_load.py`.
"""

import argparse
import colorsys
import itertools
import math
import signal
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.colors import same_color, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Button, TextBox

from config import (
    CarConfig,
    DEFAULT_CAR_COLORS,
    SimConfig,
    VisualConfig,
    WorldConfig,
    make_comparison_cars,
    parse_car_spec,
)
from save_load import LiveSimBuffer, load_checkpoint
from sim import get_car_circles, start_live_simulation, start_multi_live_simulation
from world import OccupancyGrid, eval_uniform_cubic_bspline_2d

FAILSAFE_LABELS = {0: "NOMINAL", 1: "SHIFTED", 2: "FAILSAFE_BRAKE"}


class _SafeTextBox(TextBox):
    """TextBox with resize-safe event handling, clear active styling, and Enter-to-commit."""

    def __init__(
        self,
        ax,
        label,
        initial: str = "",
        *,
        color: str = "#ffffff",
        hovercolor: str = "#eef2f6",
        activecolor: str = "#d6e0ec",
        active_edgecolor: str = "#2b6cb0",
        idle_edgecolor: str = "#888888",
        label_pad: float = 0.01,
        textalignment: str = "left",
    ):
        super().__init__(
            ax,
            label,
            initial=initial,
            color=color,
            hovercolor=hovercolor,
            label_pad=label_pad,
            textalignment=textalignment,
        )
        self.activecolor = activecolor
        self.active_edgecolor = active_edgecolor
        self.idle_edgecolor = idle_edgecolor
        self._apply_box_style(active=False)

    def _apply_box_style(self, active: bool, hovered: bool = False) -> None:
        fc = self.activecolor if active else (self.hovercolor if hovered else self.color)
        self.ax.set_facecolor(fc)
        ec = self.active_edgecolor if active else self.idle_edgecolor
        lw = 1.8 if active else 0.8
        for spine in self.ax.spines.values():
            spine.set_edgecolor(ec)
            spine.set_linewidth(lw)

    def _resize(self, event) -> None:
        # Deliberately omit @_call_with_reparented_event: ResizeEvent has no 'inaxes' attribute.
        if self.capturekeystrokes:
            self.stop_typing()

    def begin_typing(self) -> None:
        super().begin_typing()
        self._apply_box_style(active=True)

    def stop_typing(self) -> None:
        self._apply_box_style(active=False)
        super().stop_typing()

    def _motion(self, event) -> None:
        if self.ignore(event) or self.capturekeystrokes:
            return
        hovered = bool(self.ax.contains(event)[0])
        c = self.hovercolor if hovered else self.color
        if not same_color(c, self.ax.get_facecolor()):
            self.ax.set_facecolor(c)
            if self.drawon:
                self.ax.get_figure(root=True).canvas.draw()

    def _keypress(self, event) -> None:
        if not self.ignore(event) and self.capturekeystrokes and event.key in ("enter", "return"):
            self.stop_typing()
            return
        super()._keypress(event)


def car_hue_shades(hex_color: str) -> dict[str, str]:
    """Derives hue-matched shades differing in value/luminance for trail, body, horizon, and tail."""
    r, g, b = to_rgb(hex_color)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    trail = to_hex(colorsys.hsv_to_rgb(h, min(max(s, 0.65), 1.0), min(max(v * 0.62, 0.25), 0.55)))
    horizon = to_hex(colorsys.hsv_to_rgb(h, min(s, 0.85), max(min(v * 1.28, 1.0), 0.90)))
    tail = to_hex(colorsys.hsv_to_rgb(h, max(s * 0.45, 0.28), min(max(v * 1.15, 0.82), 0.98)))
    tint = to_hex(colorsys.hsv_to_rgb(h, min(s * 0.28, 0.26), 0.97))
    return {
        "trail": trail,
        "body": to_hex((r, g, b)),
        "horizon": horizon,
        "tail": tail,
        "tint": tint,
    }


def _compute_optimal_grid(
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


def _checkpoint_to_source_dict(ckpt: dict) -> dict:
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


def _dedup_sfc_polygons(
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


def _read_source_arrays(source: dict | LiveSimBuffer, cfg: SimConfig, n_total: int) -> dict:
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


def car_polygon_points(x: float, y: float, psi: float, length: float = 3.2, width: float = 1.6) -> np.ndarray:
    corners_local = np.array([
        [-0.4, -width / 2],
        [length - 0.4, -width / 2],
        [length - 0.4, width / 2],
        [-0.4, width / 2],
    ])
    c, s = np.cos(psi), np.sin(psi)
    rot = np.array([[c, -s], [s, c]])
    return corners_local @ rot.T + np.array([x, y])


def _build_masked_segments(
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


def _split_horizon_by_limit(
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
        _build_masked_segments(px, py, is_fric_brake),
        _build_masked_segments(px, py, is_fric_accel),
        _build_masked_segments(px, py, is_other),
    )


def _split_accel_by_limit(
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
        _build_masked_segments(ts, a_long, is_fric_brake),
        _build_masked_segments(ts, a_long, is_fric_accel),
        _build_masked_segments(ts, a_long, is_other),
    )


def _stacked_bar_verts(ts: np.ndarray, y0: np.ndarray, y1: np.ndarray, width: float) -> np.ndarray | list:
    """Vectorized (N, 4, 2) rectangle vertices for a single stacked bar layer."""
    if ts.size == 0:
        return []
    hw = 0.5 * width
    verts = np.empty((ts.size, 4, 2), dtype=np.float64)
    verts[:, 0, 0] = ts - hw
    verts[:, 0, 1] = y0
    verts[:, 1, 0] = ts + hw
    verts[:, 1, 1] = y0
    verts[:, 2, 0] = ts + hw
    verts[:, 2, 1] = y1
    verts[:, 3, 0] = ts - hw
    verts[:, 3, 1] = y1
    return verts


def animate_results(
    source: dict | LiveSimBuffer,
    show_kamm_circle: bool | None = None,
    match_car_color: bool | None = None,
    visual: VisualConfig | None = None,
) -> None:
    is_live = isinstance(source, LiveSimBuffer)
    cfg: SimConfig = source.cfg if is_live else source["cfg"]
    vis_cfg = visual if visual is not None else cfg.visual_config()
    show_kamm = vis_cfg.show_kamm_circle if show_kamm_circle is None else bool(show_kamm_circle)
    lw_scale = max(0.1, float(vis_cfg.graph_line_width))
    track = source.track if is_live else source["track"]
    periodic = source.periodic if is_live else source["periodic"]
    track_len = source.track_length if is_live else source["track_length"]
    n_total = source.n_steps if is_live else len(source["time"])
    t_all = source.time if is_live else source["time"]
    init_pose = source.states[0, :3] if is_live else source["states"][0, :3]
    shades = car_hue_shades(cfg.car_color)
    hue_state = {"enabled": vis_cfg.match_path_color_to_car if match_car_color is None else bool(match_car_color)}

    center, left_wall, right_wall = track["center"], track["left"], track["right"]
    obstacles = track.get("obstacles", None)

    a_fric = cfg.mu * cfg.g
    max_steer_deg = np.rad2deg(cfg.max_steer)
    u_bspline_plot = np.linspace(0.0, float(cfg.bspline_n_ctrl - 3), 120)

    # Local occupancy grid replayed in sync with the active playback frame
    vis_grid = OccupancyGrid.from_track(cfg, track)
    vis_grid.mark_footprint_free(*init_pose)

    fig = plt.figure(figsize=(14.5, 8.6), layout="constrained")
    fig.canvas.manager.set_window_title(
        f"Stage 7: Zero-Rebuild MPCC + SFCs + v_cap + Active Perception ({cfg.track_type})"
    )
    gs = GridSpec(1, 2, width_ratios=[1.65, 1.0], figure=fig)

    if show_kamm:
        gs_left = gs[0, 0].subgridspec(3, 1, height_ratios=[0.11, 1.0, 0.72])
        ax_hud = fig.add_subplot(gs_left[0])
        ax_map = fig.add_subplot(gs_left[1])
        ax_gg = fig.add_subplot(gs_left[2])
    else:
        gs_left = gs[0, 0].subgridspec(2, 1, height_ratios=[0.075, 1.0])
        ax_hud = fig.add_subplot(gs_left[0])
        ax_map = fig.add_subplot(gs_left[1])
        ax_gg = None

    ax_hud.axis("off")
    hud_text = ax_hud.text(
        0.0, 0.5, "", transform=ax_hud.transAxes, va="center", ha="left",
        family="monospace", fontsize=8.3,
    )

    # Map axes: Occupancy Grid + Walls + Obstacles + SFCs + Trail + Splines + Horizon + LiDAR + Car
    occ_img = ax_map.imshow(
        vis_grid.to_rgb(),
        origin="lower",
        extent=vis_grid.extent,
        interpolation="nearest",
        zorder=1,
    )

    left_wall_line = None
    right_wall_line = None
    cap_wall_line = None
    if vis_cfg.show_track_outline:
        (left_wall_line,) = ax_map.plot(
            left_wall[:, 0], left_wall[:, 1], "-", color="#222222", lw=1.1, alpha=0.65, zorder=2, label="True walls"
        )
        (right_wall_line,) = ax_map.plot(
            right_wall[:, 0], right_wall[:, 1], "-", color="#222222", lw=1.1, alpha=0.65, zorder=2
        )
        if not periodic:
            (cap_wall_line,) = ax_map.plot(
                [left_wall[-1, 0], right_wall[-1, 0]],
                [left_wall[-1, 1], right_wall[-1, 1]],
                "-", color="#222222", lw=1.8, alpha=0.75, zorder=2,
            )

    obstacle_patches = []
    if obstacles is not None and len(obstacles) > 0:
        for idx, (ox, oy, orad) in enumerate(obstacles):
            op = Circle(
                (ox, oy), orad, fc="#444444", ec="#111111", lw=1.2, alpha=0.85, zorder=2.5,
                label="Obstacles" if idx == 0 else None,
            )
            ax_map.add_patch(op)
            obstacle_patches.append(op)

    # Stage 7: Safe Flight Corridors (horizon + fainter contingency tail)
    sfc_tail_polys = PolyCollection(
        [],
        facecolors=(0.61, 0.35, 0.71, 0.04),
        edgecolors=(0.61, 0.35, 0.71, 0.24),
        linewidths=0.6,
        linestyle="--",
        zorder=3.1,
        label="SFC tail",
    )
    ax_map.add_collection(sfc_tail_polys)
    sfc_polys = PolyCollection(
        [],
        facecolors=(0.09, 0.75, 0.81, 0.06),
        edgecolors=(0.05, 0.55, 0.65, 0.35),
        linewidths=0.7,
        zorder=3.2,
        label="SFC corridors",
    )
    ax_map.add_collection(sfc_polys)

    (trail_line,) = ax_map.plot(
        [], [], "-o", color="#1f77b4", lw=1.0, ms=2.0, mew=0, zorder=4.0, label="Driven"
    )
    spline_rest_line = None
    if vis_cfg.show_track_spline:
        (spline_rest_line,) = ax_map.plot(
            center[:, 0], center[:, 1], ":", color="#7b2cbf", lw=1.1, alpha=0.38, zorder=4.4, label="Track centerline"
        )
    (local_bspline_line,) = ax_map.plot(
        [], [], "--", color="#00b4d8", lw=1.4, alpha=0.90, zorder=4.6, label="Local B-spline"
    )
    (proj_link,) = ax_map.plot(
        [], [], ":", color="magenta", lw=1.0, zorder=4.7, label="Spline projection"
    )

    (horizon_dots_line,) = ax_map.plot([], [], "o", color="black", ms=3.0, mew=0, zorder=4.8)
    (horizon_hue_line,) = ax_map.plot(
        [], [], "-", color=shades["horizon"], lw=1.6, zorder=5.0, label="MPC: horizon (hue)"
    )
    (horizon_other_line,) = ax_map.plot([], [], "-", color="#ff7f0e", lw=1.0, zorder=5.0, label="MPC: other")
    (horizon_accel_line,) = ax_map.plot([], [], "-", color="#ffd700", lw=1.0, zorder=5.0, label="MPC: fric+accel")
    (horizon_brake_line,) = ax_map.plot([], [], "-", color="#d62728", lw=1.0, zorder=5.0, label="MPC: fric+brake")
    (contingency_tail_line,) = ax_map.plot(
        [], [], "--o", color="#9b59b6", lw=1.4, ms=3.2, mew=0, alpha=0.9, zorder=5.1,
        label="Contingency braking tail",
    )
    (failsafe_brake_trail_line,) = ax_map.plot([], [], "-", color="#ff0040", lw=2.0, zorder=5.5, label="Driven: FAILSAFE_BRAKE")

    # Active perception visibility gradient indicator (drawn underneath blue path for all driven steps)
    (vis_grad_line,) = ax_map.plot(
        [], [], "-", color="#32cd32", lw=1.5, zorder=3.6, label="Active vis grad"
    )
    (lidar_hits_plot,) = ax_map.plot([], [], ".", color="#ff1a1a", ms=3.2, mew=0, zorder=7.5, label="LiDAR hits")

    car_patch = Polygon(car_polygon_points(*init_pose), closed=True, fc="#2ca02c", ec="black", lw=1.2, zorder=6.0)
    ax_map.add_patch(car_patch)

    circle_patches = []
    for idx, (cx, cy) in enumerate(get_car_circles(*init_pose, cfg)):
        cp = Circle(
            (cx, cy), cfg.circle_radius, fc="none", ec="#17becf", lw=1.2, ls="--", zorder=7.0,
            label="3-circle footprint" if idx == 0 else None,
        )
        ax_map.add_patch(cp)
        circle_patches.append(cp)

    all_walls = np.vstack([left_wall, right_wall])
    margin = 3.5
    ax_map.set_xlim(all_walls[:, 0].min() - margin, all_walls[:, 0].max() + margin)
    ax_map.set_ylim(all_walls[:, 1].min() - margin, all_walls[:, 1].max() + margin)
    ax_map.set_aspect("equal", adjustable="box")
    if show_kamm:
        ax_map.set_anchor("N")
    ax_map.grid(True, alpha=0.25)
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")
    map_legend = ax_map.legend(loc="upper right", fontsize=7.2, ncol=2, framealpha=0.88)
    map_legend.set_zorder(9)

    # Right column: 4 stacked plots — (1) Velocity + v_cap, (2) Acceleration, (3) Steering, (4) Compute
    gs_right = gs[0, 1].subgridspec(4, 1, height_ratios=[1.0, 1.0, 0.9, 0.95])
    t_end = max(cfg.dt, n_total * cfg.dt)

    # 1. Velocity + Stage 7 v_cap(theta_0)
    ax_v = fig.add_subplot(gs_right[0])
    (v_line,) = ax_v.plot([], [], color="#1f77b4", lw=0.75 * lw_scale, label="v")
    (vt_line,) = ax_v.plot([], [], color="#ff7f0e", ls="--", lw=0.6 * lw_scale, label="v_theta")
    (vcap_line,) = ax_v.plot([], [], color="#b22222", ls="-.", lw=0.65 * lw_scale, label="v_cap(0)")
    ax_v.axhline(cfg.max_speed, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_v = ax_v.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_v.set_xlim(0.0, t_end)
    ax_v.set_ylim(-0.5, cfg.max_speed * 1.10)
    ax_v.set_ylabel("Vel [m/s]")
    ax_v.tick_params(labelbottom=False)
    ax_v.grid(True, alpha=0.3)
    ax_v.legend(loc="lower right", fontsize=7.2, ncol=3)

    # 2. Acceleration (color-coded to match MPC horizon)
    ax_a = fig.add_subplot(gs_right[1], sharex=ax_v)
    (a_other_line,) = ax_a.plot([], [], color="#ff7f0e", lw=0.8 * lw_scale, zorder=3.0, label="a: other")
    (a_accel_line,) = ax_a.plot([], [], color="#ffd700", lw=0.8 * lw_scale, zorder=3.1, label="a: fric+accel")
    (a_brake_line,) = ax_a.plot([], [], color="#d62728", lw=0.8 * lw_scale, zorder=3.2, label="a: fric+brake")
    (power_line,) = ax_a.plot([], [], color="purple", ls="--", lw=0.5 * lw_scale, zorder=2.5, label="power limit")
    ax_a.axhline(0.0, color="gray", ls=":", lw=0.5 * lw_scale, zorder=1.5)
    ax_a.axhline(cfg.max_brake, color="red", ls=":", lw=0.5 * lw_scale, zorder=1.5)
    cursor_a = ax_a.axvline(0, color="red", lw=0.6 * lw_scale, zorder=5.0)
    ax_a.set_ylim(cfg.max_brake * 1.15, cfg.max_accel * 1.15)
    ax_a.set_ylabel("Accel [m/s²]")
    ax_a.tick_params(labelbottom=False)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=7.0, ncol=2, framealpha=0.85)

    # 3. Steering
    ax_delta = fig.add_subplot(gs_right[2], sharex=ax_v)
    (steer_line,) = ax_delta.plot([], [], color="#2ca02c", lw=0.75 * lw_scale, label="delta")
    ax_delta.axhline(0.0, color="gray", ls=":", lw=0.5 * lw_scale)
    ax_delta.axhline(max_steer_deg, color="red", ls=":", lw=0.5 * lw_scale)
    ax_delta.axhline(-max_steer_deg, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_delta = ax_delta.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_delta.set_ylim(-max_steer_deg * 1.15, max_steer_deg * 1.15)
    ax_delta.set_ylabel("Steer [deg]")
    ax_delta.tick_params(labelbottom=False)
    ax_delta.grid(True, alpha=0.3)

    # 4. Compute Time Stacked Bar Chart [ms] (MPC, LiDAR, Grid, Plan/SFC, Other)
    ax_prof = fig.add_subplot(gs_right[3], sharex=ax_v)
    dt_ms = cfg.dt * 1000.0
    bar_width = cfg.dt
    bar_solve = PolyCollection([], facecolors="#1f77b4", edgecolors="none", snap=False, zorder=2.0, label="MPC")
    bar_lidar = PolyCollection([], facecolors="#ff7f0e", edgecolors="none", snap=False, zorder=2.1, label="LiDAR")
    bar_grid = PolyCollection([], facecolors="#2ca02c", edgecolors="none", snap=False, zorder=2.2, label="Grid")
    bar_planner = PolyCollection([], facecolors="#9467bd", edgecolors="none", snap=False, zorder=2.25, label="Plan/SFC")
    bar_other = PolyCollection([], facecolors="#7f7f7f", edgecolors="none", snap=False, zorder=2.3, label="Other")
    for poly in (bar_solve, bar_lidar, bar_grid, bar_planner, bar_other):
        ax_prof.add_collection(poly)

    dt_cap_line = ax_prof.axhline(dt_ms, color="red", ls=":", lw=0.6 * lw_scale, zorder=4.0, label=f"dt ({dt_ms:.0f} ms)")
    cursor_prof = ax_prof.axvline(0, color="red", lw=0.6 * lw_scale, zorder=5.0)
    ax_prof.set_ylim(0.0, dt_ms * 1.15)
    ax_prof.set_ylabel("Compute [ms]")
    ax_prof.set_xlabel("Time [s]")
    ax_prof.grid(True, alpha=0.3)
    prof_legend = ax_prof.legend(loc="upper right", fontsize=6.6, ncol=3, framealpha=0.88)
    prof_legend.set_zorder(6.0)

    # Optional bottom-left: Live Kamm's Circle (G-G Diagram)
    gg_all_line = None
    gg_trail = None
    gg_dot = None
    if show_kamm and ax_gg is not None:
        fric_circle = Circle((0, 0), a_fric, fill=False, ec="red", ls="--", lw=1.8, label=f"mu*g = {a_fric:.1f}")
        ax_gg.add_patch(fric_circle)
        (gg_all_line,) = ax_gg.plot([], [], color="lightgray", lw=0.8, alpha=0.7)
        (gg_trail,) = ax_gg.plot([], [], color="#1f77b4", lw=1.5)
        (gg_dot,) = ax_gg.plot([], [], "o", color="#d62728", ms=7, zorder=6)

        lim = a_fric * 1.25
        ax_gg.set_xlim(-lim, lim)
        ax_gg.set_ylim(-lim, lim)
        ax_gg.axhline(0, color="black", lw=0.6, alpha=0.4)
        ax_gg.axvline(0, color="black", lw=0.6, alpha=0.4)
        ax_gg.set_aspect("equal", adjustable="box")
        ax_gg.set_anchor("NE")
        ax_gg.grid(True, alpha=0.3)
        ax_gg.set_title("Kamm's Circle (G-G)")
        ax_gg.set_xlabel("a_lat [m/s²]")
        ax_gg.set_ylabel("a_long [m/s²]")
        ax_gg.legend(loc="upper right", fontsize=8)

    map_artists = [occ_img]
    if left_wall_line is not None:
        map_artists.append(left_wall_line)
    if right_wall_line is not None:
        map_artists.append(right_wall_line)
    if cap_wall_line is not None:
        map_artists.append(cap_wall_line)
    map_artists.extend(obstacle_patches)
    map_artists.extend([
        sfc_tail_polys,
        sfc_polys,
        vis_grad_line,
        trail_line,
        *([spline_rest_line] if spline_rest_line is not None else []),
        local_bspline_line,
        proj_link,
        horizon_dots_line,
        horizon_hue_line,
        horizon_other_line,
        horizon_accel_line,
        horizon_brake_line,
        contingency_tail_line,
        failsafe_brake_trail_line,
        car_patch,
        *circle_patches,
        lidar_hits_plot,
        map_legend,
    ])
    all_artists = [
        hud_text,
        *map_artists,
        v_line, vt_line, vcap_line, cursor_v,
        power_line, a_other_line, a_accel_line, a_brake_line, cursor_a,
        steer_line, cursor_delta,
        bar_solve, bar_lidar, bar_grid, bar_planner, bar_other, dt_cap_line, cursor_prof, prof_legend,
    ]
    if show_kamm:
        all_artists.extend([gg_all_line, gg_trail, gg_dot])
    all_artists_tuple = tuple(all_artists)

    for artist in all_artists_tuple:
        artist.set_animated(True)
    fig.canvas.draw()
    fig.set_layout_engine("none")

    play = {"frame": 0, "paused": False, "last_plotted": 0, "grid_frame": -1}
    interrupted = {"flag": False}

    def on_sigint(_sig, _frame):
        interrupted["flag"] = True
        if is_live:
            source.request_stop()

    def apply_single_color_mode():
        if hue_state["enabled"]:
            trail_line.set_color(shades["trail"])
            car_patch.set_facecolor(shades["body"])
            contingency_tail_line.set_color(shades["tail"])
            horizon_hue_line.set_visible(True)
            horizon_other_line.set_visible(False)
            horizon_accel_line.set_visible(False)
            horizon_brake_line.set_visible(False)
        else:
            trail_line.set_color("#1f77b4")
            car_patch.set_facecolor("#2ca02c")
            contingency_tail_line.set_color("#9b59b6")
            horizon_hue_line.set_visible(False)
            horizon_other_line.set_visible(True)
            horizon_accel_line.set_visible(True)
            horizon_brake_line.set_visible(True)

    apply_single_color_mode()

    def on_key(event):
        n_ready = source.status()[0] if is_live else n_total
        if event.key == " ":
            play["paused"] = not play["paused"]
        elif event.key == "right" and n_ready > 0:
            play["frame"] = min(play["frame"] + 10, n_ready - 1)
        elif event.key == "left" and n_ready > 0:
            play["frame"] = max(play["frame"] - 10, 0)
        elif event.key == "c":
            hue_state["enabled"] = not hue_state["enabled"]
            apply_single_color_mode()
            fig.canvas.draw()

    def on_close(_event):
        if is_live:
            source.request_stop()

    graph_axes = (ax_v, ax_a, ax_delta, ax_prof)
    scrub = {"active": False, "was_paused": False, "last_draw_t": 0.0}

    def _scrub_to_xdata(xdata: float) -> None:
        n_ready = source.status()[0] if is_live else n_total
        if n_ready <= 0:
            return
        play["frame"] = int(np.clip(round(float(xdata) / cfg.dt), 0, n_ready - 1))

    def on_mouse_press(event):
        if event.button != 1 or event.inaxes not in graph_axes or event.xdata is None:
            return
        tb = getattr(fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return
        scrub["was_paused"] = play["paused"]
        scrub["active"] = True
        play["paused"] = True
        scrub["last_draw_t"] = time.perf_counter()
        _scrub_to_xdata(event.xdata)

    def on_mouse_move(event):
        if not scrub["active"]:
            return
        now = time.perf_counter()
        if now - scrub["last_draw_t"] < 0.04:
            return
        if event.inaxes in graph_axes and event.xdata is not None:
            xdata = event.xdata
        elif event.x is not None and event.y is not None:
            xdata = float(ax_v.transData.inverted().transform((event.x, event.y))[0])
        else:
            return
        _scrub_to_xdata(xdata)
        scrub["last_draw_t"] = now

    def on_mouse_release(event):
        if not scrub["active"]:
            return
        if event.inaxes in graph_axes and event.xdata is not None:
            _scrub_to_xdata(event.xdata)
        scrub["active"] = False
        play["paused"] = scrub["was_paused"]

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", on_close)
    fig.canvas.mpl_connect("button_press_event", on_mouse_press)
    fig.canvas.mpl_connect("motion_notify_event", on_mouse_move)
    fig.canvas.mpl_connect("button_release_event", on_mouse_release)

    def sync_vis_grid(target_frame: int, origins: np.ndarray, angles: np.ndarray, ranges: np.ndarray, hits: np.ndarray):
        if target_frame == play["grid_frame"]:
            return
        if target_frame < play["grid_frame"]:
            vis_grid.reset()
            vis_grid.mark_footprint_free(*init_pose)
            play["grid_frame"] = -1
        for idx in range(play["grid_frame"] + 1, target_frame + 1):
            vis_grid.update_from_polar(origins[idx], angles[idx], ranges[idx], hits[idx])
        play["grid_frame"] = target_frame
        occ_img.set_data(vis_grid.to_rgb())

    def init():
        return all_artists_tuple

    in_update = {"flag": False}
    reblitting = {"flag": False}

    def update(_tick: int):
        in_update["flag"] = True
        try:
            return _update_inner(_tick)
        finally:
            in_update["flag"] = False

    def _update_inner(_tick: int):
        if interrupted["flag"]:
            plt.close(fig)
            return all_artists_tuple

        if is_live:
            n_ready, done, err = source.status()
            states = source.states
            controls = source.controls
            v_theta = source.v_theta
            progress = source.progress
            ref_proj = source.ref_proj
            preds = source.predictions
            a_lat = source.a_lat
            solve_ms = source.solve_times_ms
            lidar_ms = getattr(source, "lidar_times_ms", np.zeros_like(solve_ms))
            grid_ms = getattr(source, "grid_times_ms", np.zeros_like(solve_ms))
            planner_ms = getattr(source, "planner_times_ms", np.zeros_like(solve_ms))
            other_ms = getattr(source, "other_times_ms", np.zeros_like(solve_ms))
            d_visible = source.d_visible
            min_clearance = source.min_clearance
            failsafe_mode = source.failsafe_mode
            lidar_origins = source.lidar_origins
            lidar_angles = source.lidar_angles
            lidar_ranges = source.lidar_ranges
            lidar_hits = source.lidar_hits
            mapped_free_area = source.mapped_free_area
            vcap_0_arr = getattr(source, "vcap_0", np.full_like(solve_ms, cfg.max_speed))
            g_vis_arr = getattr(source, "g_vis", np.zeros((len(solve_ms), 2)))
            bspline_ctrl_arr = getattr(source, "bspline_ctrl", None)
            sfc_corners_arr = getattr(source, "sfc_corners", None)
            sfc_tail_corners_arr = getattr(source, "sfc_tail_corners", None)
            contingency_preds_arr = getattr(source, "contingency_preds", None)
        else:
            n_ready, done, err = n_total, True, None
            states = source["states"]
            controls = source["controls"]
            v_theta = source["v_theta"]
            progress = source["progress"]
            ref_proj = source["ref_proj"]
            preds = source["predictions"]
            a_lat = source["a_lat"]
            solve_ms = source["solve_times_ms"]
            lidar_ms = source.get("lidar_times_ms", np.zeros_like(solve_ms))
            grid_ms = source.get("grid_times_ms", np.zeros_like(solve_ms))
            planner_ms = source.get("planner_times_ms", np.zeros_like(solve_ms))
            other_ms = source.get("other_times_ms", np.zeros_like(solve_ms))
            d_visible = source["d_visible"]
            min_clearance = source["min_clearance"]
            failsafe_mode = source["failsafe_mode"]
            lidar_origins = source["lidar_origins"]
            lidar_angles = source["lidar_angles"]
            lidar_ranges = source["lidar_ranges"]
            lidar_hits = source["lidar_hits"]
            mapped_free_area = source["mapped_free_area"]
            vcap_0_arr = source.get("vcap_0", np.full_like(solve_ms, cfg.max_speed))
            g_vis_arr = source.get("g_vis", np.zeros((len(solve_ms), 2)))
            bspline_ctrl_arr = source.get("bspline_ctrl", None)
            sfc_corners_arr = source.get("sfc_corners", None)
            sfc_tail_corners_arr = source.get("sfc_tail_corners", None)
            contingency_preds_arr = source.get("contingency_preds", None)

        if n_ready == 0:
            status_msg = f"ERROR: {err}" if err else f"Generating step 0/{n_total}..."
            hud_text.set_text(status_msg)
            return all_artists_tuple

        if n_ready != play["last_plotted"]:
            ts = t_all[:n_ready]
            vs = states[:n_ready, 3]
            a_long_arr = controls[:n_ready, 0]
            a_lat_arr = a_lat[:n_ready]

            v_line.set_data(ts, vs)
            vt_line.set_data(ts, v_theta[:n_ready])
            vcap_line.set_data(ts, vcap_0_arr[:n_ready])

            (ab_x, ab_y), (aa_x, aa_y), (ao_x, ao_y) = _split_accel_by_limit(ts, a_long_arr, a_lat_arr, cfg)
            a_brake_line.set_data(ab_x, ab_y)
            a_accel_line.set_data(aa_x, aa_y)
            a_other_line.set_data(ao_x, ao_y)
            power_line.set_data(ts, np.minimum(cfg.max_accel, cfg.power_to_mass / (vs + 0.1)))

            steer_line.set_data(ts, np.rad2deg(states[:n_ready, 4]))

            # Stacked compute-time bars (bottom -> top: MPC, LiDAR, Grid, Plan/SFC, Other)
            y0 = np.zeros(n_ready, dtype=np.float64)
            y1 = solve_ms[:n_ready]
            y2 = y1 + lidar_ms[:n_ready]
            y3 = y2 + grid_ms[:n_ready]
            y4 = y3 + planner_ms[:n_ready]
            y5 = y4 + other_ms[:n_ready]
            bar_solve.set_verts(_stacked_bar_verts(ts, y0, y1, bar_width))
            bar_lidar.set_verts(_stacked_bar_verts(ts, y1, y2, bar_width))
            bar_grid.set_verts(_stacked_bar_verts(ts, y2, y3, bar_width))
            bar_planner.set_verts(_stacked_bar_verts(ts, y3, y4, bar_width))
            bar_other.set_verts(_stacked_bar_verts(ts, y4, y5, bar_width))

            peak_ms = float(np.max(y5)) if n_ready > 0 else 0.0
            cur_ymax = ax_prof.get_ylim()[1]
            if peak_ms > 0.95 * cur_ymax:
                ax_prof.set_ylim(0.0, max(dt_ms * 1.15, peak_ms * 1.15))
                fig.canvas.draw()

            if show_kamm_circle:
                gg_all_line.set_data(a_lat_arr, a_long_arr)
            play["last_plotted"] = n_ready

        frame = min(play["frame"], n_ready - 1)
        sync_vis_grid(frame, lidar_origins, lidar_angles, lidar_ranges, lidar_hits)

        x, y, psi, v, _ = states[frame]
        xr, yr = ref_proj[frame]
        a_long_f = controls[frame, 0]

        # Stage 7 map overlays: deduplicated SFC polygons (horizon + fainter tail), local B-spline, vis grad
        sfc_stride = 1 if cfg.sfc_expansion_mode == "polygon_decomp" else 2
        hz_keys: set = set()
        if sfc_corners_arr is not None and sfc_corners_arr.shape[0] > frame:
            hz_verts, hz_keys = _dedup_sfc_polygons(sfc_corners_arr[frame], stride=sfc_stride)
            sfc_polys.set_verts(hz_verts)
        else:
            sfc_polys.set_verts([])
        if sfc_tail_corners_arr is not None and sfc_tail_corners_arr.shape[0] > frame:
            tl_verts, _ = _dedup_sfc_polygons(sfc_tail_corners_arr[frame], exclude_keys=hz_keys, stride=1)
            sfc_tail_polys.set_verts(tl_verts)
        else:
            sfc_tail_polys.set_verts([])

        if bspline_ctrl_arr is not None and bspline_ctrl_arr.shape[0] > frame:
            ctrl_f = bspline_ctrl_arr[frame].astype(np.float64)
            if np.any(ctrl_f != 0.0):
                pos_b, _, _ = eval_uniform_cubic_bspline_2d(ctrl_f, u_bspline_plot)
                local_bspline_line.set_data(pos_b[0], pos_b[1])
            else:
                local_bspline_line.set_data([], [])
        else:
            local_bspline_line.set_data([], [])

        gvs_hist = g_vis_arr[: frame + 1]
        gv_norms = np.hypot(gvs_hist[:, 0], gvs_hist[:, 1])
        gv_norm = float(gv_norms[frame])
        valid_gv = np.nonzero(gv_norms > 1e-3)[0]
        if valid_gv.size > 0:
            n_v = valid_gv.size
            scales = np.minimum(6.0, 0.8 * gv_norms[valid_gv]) / gv_norms[valid_gv]
            vx0 = states[valid_gv, 0]
            vy0 = states[valid_gv, 1]
            vxs = np.full(3 * n_v, np.nan, dtype=np.float64)
            vys = np.full(3 * n_v, np.nan, dtype=np.float64)
            vxs[0::3] = vx0
            vxs[1::3] = vx0 + gvs_hist[valid_gv, 0] * scales
            vys[0::3] = vy0
            vys[1::3] = vy0 + gvs_hist[valid_gv, 1] * scales
            vis_grad_line.set_data(vxs, vys)
        else:
            vis_grad_line.set_data([], [])

        # Current-tick LiDAR ray intersection points
        hit_mask = lidar_hits[frame]
        if np.any(hit_mask):
            ox, oy = lidar_origins[frame]
            ang_h = lidar_angles[frame, hit_mask]
            rng_h = lidar_ranges[frame, hit_mask]
            lidar_hits_plot.set_data(ox + rng_h * np.cos(ang_h), oy + rng_h * np.sin(ang_h))
        else:
            lidar_hits_plot.set_data([], [])

        car_patch.set_xy(car_polygon_points(x, y, psi))
        for cp, (cx, cy) in zip(circle_patches, get_car_circles(x, y, psi, cfg)):
            cp.center = (cx, cy)

        trail_line.set_data(states[: frame + 1, 0], states[: frame + 1, 1])
        if frame > 0:
            eb_x, eb_y = _build_masked_segments(
                states[: frame + 1, 0], states[: frame + 1, 1], failsafe_mode[:frame] == 2
            )
            failsafe_brake_trail_line.set_data(eb_x, eb_y)
        else:
            failsafe_brake_trail_line.set_data([], [])

        X_pred_f = preds[frame]
        horizon_dots_line.set_data(X_pred_f[0, :], X_pred_f[1, :])
        if hue_state["enabled"]:
            horizon_hue_line.set_data(X_pred_f[0, :], X_pred_f[1, :])
            horizon_brake_line.set_data([], [])
            horizon_accel_line.set_data([], [])
            horizon_other_line.set_data([], [])
        else:
            horizon_hue_line.set_data([], [])
            (bx, by), (ax_seg, ay_seg), (ox_seg, oy_seg) = _split_horizon_by_limit(X_pred_f, cfg)
            horizon_brake_line.set_data(bx, by)
            horizon_accel_line.set_data(ax_seg, ay_seg)
            horizon_other_line.set_data(ox_seg, oy_seg)
        if contingency_preds_arr is not None and np.all(np.isfinite(contingency_preds_arr[frame, :2, :])):
            contingency_tail_line.set_data(
                contingency_preds_arr[frame, 0, :], contingency_preds_arr[frame, 1, :]
            )
        else:
            contingency_tail_line.set_data([], [])

        proj_link.set_data([x, xr], [y, yr])

        t_now = t_all[frame]
        cursor_v.set_xdata([t_now, t_now])
        cursor_a.set_xdata([t_now, t_now])
        cursor_delta.set_xdata([t_now, t_now])
        cursor_prof.set_xdata([t_now, t_now])

        if show_kamm_circle:
            start_idx = max(0, frame - 25)
            gg_trail.set_data(a_lat[start_idx : frame + 1], controls[start_idx : frame + 1, 0])
            gg_dot.set_data([a_lat[frame]], [a_long_f])

        a_tot = np.hypot(a_long_f, a_lat[frame])
        fs_label = FAILSAFE_LABELS[int(failsafe_mode[frame])]
        dist_str = (
            f"dist = {progress[frame]:5.1f} m (lap {progress[frame] / track_len:.2f})"
            if periodic
            else f"dist = {progress[frame]:4.1f}/{track_len:.1f} m"
        )
        gen_tag = "" if done else f" | LIVE {n_ready}/{n_total}"
        if play["paused"]:
            gen_tag += " [PAUSED]"
        tot_ms_f = solve_ms[frame] + lidar_ms[frame] + grid_ms[frame] + planner_ms[frame] + other_ms[frame]
        hud_text.set_text(
            f"t = {t_now:4.1f} s | v/vcap = {v:4.1f}/{vcap_0_arr[frame]:4.1f} m/s | {dist_str} | "
            f"front = {d_visible[frame]:4.1f} m | |g_vis| = {gv_norm:4.1f}{gen_tag}\n"
            f"|a| = {a_tot:4.2f}/{a_fric:.2f} | clr = {min_clearance[frame]:+5.2f} m | "
            f"free = {mapped_free_area[frame]:5.0f} m² | mode = {fs_label} | "
            f"tick = {tot_ms_f:4.1f} ms (mpc {solve_ms[frame]:4.1f}, sfc {planner_ms[frame]:3.1f})"
        )

        if not play["paused"]:
            if frame < n_ready - 1:
                play["frame"] = frame + 1
            elif done:
                play["frame"] = 0

        return all_artists_tuple

    anim = FuncAnimation(
        fig, update, init_func=init, frames=itertools.count(),
        interval=int(cfg.dt * 1000), blit=True, cache_frame_data=False,
    )

    def _on_canvas_draw(_event):
        if hasattr(anim, "_blit_cache"):
            anim._blit_cache.clear()
        if in_update["flag"] or reblitting["flag"]:
            return
        reblitting["flag"] = True
        try:
            artists = anim._drawn_artists if getattr(anim, "_drawn_artists", None) else all_artists_tuple
            anim._blit_draw(artists)
        finally:
            reblitting["flag"] = False

    fig.canvas.mpl_connect("draw_event", _on_canvas_draw)

    prev_sigint = None
    try:
        prev_sigint = signal.signal(signal.SIGINT, on_sigint)
    except ValueError:
        pass

    try:
        plt.show()
    except KeyboardInterrupt:
        if is_live:
            source.request_stop()
        plt.close(fig)
    finally:
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
    return anim


def animate_comparison(
    sources: list[dict | LiveSimBuffer],
    *,
    view_mode: str = "overlay",
    match_car_color: bool = True,
    show_kamm_circle: bool = False,
    enable_tiled_view: bool | None = None,
    visual: VisualConfig | None = None,
) -> FuncAnimation:
    """
    Side-by-side multi-car comparison dashboard:
    - "overlay": shared map with focused car's occupancy grid/SFCs/LiDAR and all cars overlaid
      using per-car hue-matched trail/horizon shades (toggleable via 'c').
    - "tiled" (deprecated, disabled by default): separate world per car laid out in English
      reading order inside a dynamic grid maximizing equal-aspect viewing scale.
    """
    if len(sources) < 2:
        raise ValueError("animate_comparison requires at least 2 simulation sources.")
    if view_mode not in ("overlay", "tiled"):
        raise ValueError(f"Invalid view_mode '{view_mode}'; expected 'overlay' or 'tiled'.")

    n_cars = len(sources)
    is_live_list = [isinstance(s, LiveSimBuffer) for s in sources]
    cfgs: list[SimConfig] = [s.cfg if lv else s["cfg"] for s, lv in zip(sources, is_live_list)]
    vis_cfg = visual if visual is not None else cfgs[0].visual_config()
    lw_scale = max(0.1, float(vis_cfg.graph_line_width))
    tiled_enabled = (
        bool(vis_cfg.enable_tiled_view)
        if enable_tiled_view is None
        else bool(enable_tiled_view)
    )
    if not tiled_enabled:
        view_mode = "overlay"
    tracks = [s.track if lv else s["track"] for s, lv in zip(sources, is_live_list)]
    periodics = [s.periodic if lv else s["periodic"] for s, lv in zip(sources, is_live_list)]
    track_lens = [s.track_length if lv else s["track_length"] for s, lv in zip(sources, is_live_list)]
    n_totals = [s.n_steps if lv else len(s["time"]) for s, lv in zip(sources, is_live_list)]
    t_alls = [s.time if lv else s["time"] for s, lv in zip(sources, is_live_list)]
    init_poses = [s.states[0, :3] if lv else s["states"][0, :3] for s, lv in zip(sources, is_live_list)]

    # Ensure unique car colors and display labels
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

    # Track bounds (shared map limits across all cars)
    all_pts = []
    for tr in tracks:
        all_pts.append(tr["left"])
        all_pts.append(tr["right"])
    all_walls = np.vstack(all_pts)
    margin = 3.5
    xlim = (float(all_walls[:, 0].min() - margin), float(all_walls[:, 0].max() + margin))
    ylim = (float(all_walls[:, 1].min() - margin), float(all_walls[:, 1].max() + margin))
    track_w = xlim[1] - xlim[0]
    track_h = ylim[1] - ylim[0]

    # Per-car occupancy grids (synced lazily for overlay focus, or all in tiled mode)
    vis_grids = [OccupancyGrid.from_track(cfgs[i], tracks[i]) for i in range(n_cars)]
    for i in range(n_cars):
        vis_grids[i].mark_footprint_free(*init_poses[i])
    u_bspline_lists = [np.linspace(0.0, float(cfgs[i].bspline_n_ctrl - 3), 120) for i in range(n_cars)]

    fig_w, fig_h = 15.2, 9.0
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.canvas.manager.set_window_title(
        f"Stage 7 Multi-Car Comparison: {' vs '.join(car_names)} ({cfgs[0].track_type})"
    )

    n_hud_rows = 1 + math.ceil(n_cars / 2)
    hud_ratio = 0.044 * n_hud_rows
    left_frac = 0.985 - 0.045
    map_h_frac = (0.965 - 0.055) * (1.0 / (1.0 + hud_ratio + 0.062))
    avail_w = fig_w * left_frac * (1.65 / 2.65)
    avail_h = fig_h * map_h_frac
    nrows, ncols = _compute_optimal_grid(n_cars, avail_w, avail_h, track_w, track_h)

    gs = GridSpec(1, 2, width_ratios=[1.65, 1.0], left=0.045, right=0.985, top=0.965, bottom=0.055, wspace=0.14, figure=fig)
    gs_left = gs[0, 0].subgridspec(3, 1, height_ratios=[hud_ratio, 1.0, 0.062], hspace=0.08)

    ax_hud = fig.add_subplot(gs_left[0])
    ax_hud.axis("off")
    hud_text = ax_hud.text(
        0.0, 0.5, "", transform=ax_hud.transAxes, va="center", ha="left",
        family="monospace", fontsize=7.8, linespacing=1.35,
    )

    # --- Overlay Map Axes (shared slot gs_left[1]) ---
    ax_map_overlay = fig.add_subplot(gs_left[1])
    ov_occ_img = ax_map_overlay.imshow(
        vis_grids[0].to_rgb(), origin="lower", extent=vis_grids[0].extent,
        interpolation="nearest", zorder=1,
    )
    ov_static_walls = []
    base_tr = tracks[0]
    show_outline_ov = bool(vis_cfg.show_track_outline)
    show_spline_ov = bool(vis_cfg.show_track_spline)
    if show_outline_ov:
        (ov_lw,) = ax_map_overlay.plot(base_tr["left"][:, 0], base_tr["left"][:, 1], "-", color="#222222", lw=1.1, alpha=0.65, zorder=2, label="True walls")
        (ov_rw,) = ax_map_overlay.plot(base_tr["right"][:, 0], base_tr["right"][:, 1], "-", color="#222222", lw=1.1, alpha=0.65, zorder=2)
        ov_static_walls.extend([ov_lw, ov_rw])
        if not periodics[0]:
            (ov_cap,) = ax_map_overlay.plot(
                [base_tr["left"][-1, 0], base_tr["right"][-1, 0]],
                [base_tr["left"][-1, 1], base_tr["right"][-1, 1]],
                "-", color="#222222", lw=1.8, alpha=0.75, zorder=2,
            )
            ov_static_walls.append(ov_cap)
    base_obs = base_tr.get("obstacles", None)
    if base_obs is not None and len(base_obs) > 0:
        for ox, oy, orad in base_obs:
            op = Circle((ox, oy), orad, fc="#444444", ec="#111111", lw=1.2, alpha=0.85, zorder=2.5)
            ax_map_overlay.add_patch(op)
            ov_static_walls.append(op)

    ov_sfc_tail_polys = PolyCollection(
        [], facecolors=(0.61, 0.35, 0.71, 0.04), edgecolors=(0.61, 0.35, 0.71, 0.24),
        linewidths=0.6, linestyle="--", zorder=3.1,
    )
    ax_map_overlay.add_collection(ov_sfc_tail_polys)
    ov_sfc_polys = PolyCollection(
        [], facecolors=(0.09, 0.75, 0.81, 0.06), edgecolors=(0.05, 0.55, 0.65, 0.35),
        linewidths=0.7, zorder=3.2,
    )
    ax_map_overlay.add_collection(ov_sfc_polys)
    ov_center_line = None
    if show_spline_ov:
        (ov_center_line,) = ax_map_overlay.plot(base_tr["center"][:, 0], base_tr["center"][:, 1], ":", color="#7b2cbf", lw=1.0, alpha=0.35, zorder=3.4)
    (ov_vis_grad,) = ax_map_overlay.plot([], [], "-", color="#32cd32", lw=1.4, zorder=3.6)
    (ov_bspline_line,) = ax_map_overlay.plot([], [], "--", color="#00b4d8", lw=1.3, alpha=0.85, zorder=4.6)
    (ov_proj_link,) = ax_map_overlay.plot([], [], ":", color="magenta", lw=1.0, zorder=4.7)
    (ov_lidar_hits,) = ax_map_overlay.plot([], [], ".", color="#ff1a1a", ms=3.0, mew=0, zorder=7.5)

    ov_circle_patches = []
    for cx, cy in get_car_circles(*init_poses[0], cfgs[0]):
        cp = Circle((cx, cy), cfgs[0].circle_radius, fc="none", ec="#17becf", lw=1.1, ls="--", zorder=7.0)
        ax_map_overlay.add_patch(cp)
        ov_circle_patches.append(cp)

    # Focused car optional friction/accel limit horizon (when hue mode toggled off with 'c')
    (ov_hz_other,) = ax_map_overlay.plot([], [], "-", color="#ff7f0e", lw=1.3, zorder=5.2)
    (ov_hz_accel,) = ax_map_overlay.plot([], [], "-", color="#ffd700", lw=1.3, zorder=5.2)
    (ov_hz_brake,) = ax_map_overlay.plot([], [], "-", color="#d62728", lw=1.3, zorder=5.2)

    ov_car_patches = []
    ov_trails = []
    ov_fs_trails = []
    ov_hz_dots = []
    ov_hz_hue = []
    ov_tail_lines = []
    for i in range(n_cars):
        sh = shades_list[i]
        (tl,) = ax_map_overlay.plot([], [], "-o", color=sh["trail"], lw=1.2, ms=1.8, mew=0, zorder=4.0 + 0.01 * i, label=car_names[i])
        (ftl,) = ax_map_overlay.plot([], [], "-", color="#ff0040", lw=2.0, zorder=5.5 + 0.01 * i)
        (hd,) = ax_map_overlay.plot([], [], "o", color=sh["horizon"], ms=2.6, mew=0, zorder=4.8 + 0.01 * i)
        (hh,) = ax_map_overlay.plot([], [], "-", color=sh["horizon"], lw=1.6, zorder=5.0 + 0.01 * i)
        (ct,) = ax_map_overlay.plot([], [], "--o", color=sh["tail"], lw=1.2, ms=2.5, mew=0, alpha=0.9, zorder=5.1 + 0.01 * i)
        cp = Polygon(car_polygon_points(*init_poses[i]), closed=True, fc=sh["body"], ec="black", lw=1.1, zorder=6.0 + 0.01 * i)
        ax_map_overlay.add_patch(cp)
        ov_trails.append(tl)
        ov_fs_trails.append(ftl)
        ov_hz_dots.append(hd)
        ov_hz_hue.append(hh)
        ov_tail_lines.append(ct)
        ov_car_patches.append(cp)

    ax_map_overlay.set_xlim(*xlim)
    ax_map_overlay.set_ylim(*ylim)
    ax_map_overlay.set_aspect("equal", adjustable="box")
    ax_map_overlay.grid(True, alpha=0.25)
    ax_map_overlay.set_xlabel("x [m]")
    ax_map_overlay.set_ylabel("y [m]")
    ov_legend = ax_map_overlay.legend(loc="upper right", fontsize=7.4, ncol=min(n_cars, 3), framealpha=0.88)
    ov_legend.set_zorder(9)

    # --- Tiled Separate-Worlds Axes (Deprecated: only constructed when enable_tiled_view=True) ---
    ax_tiles = []
    tile_bundle = []
    tile_dynamic_artists = []
    if tiled_enabled:
        gs_tiles = gs_left[1].subgridspec(nrows, ncols, wspace=0.08, hspace=0.16)
        for i in range(n_cars):
            r, c = divmod(i, ncols)
            ax_t = fig.add_subplot(gs_tiles[r, c])
            tr = tracks[i]
            sh = shades_list[i]
            t_occ = ax_t.imshow(
                vis_grids[i].to_rgb(), origin="lower", extent=vis_grids[i].extent,
                interpolation="nearest", zorder=1,
            )
            t_statics = []
            if bool(vis_cfg.show_track_outline):
                (t_lw,) = ax_t.plot(tr["left"][:, 0], tr["left"][:, 1], "-", color="#222222", lw=0.9, alpha=0.65, zorder=2)
                (t_rw,) = ax_t.plot(tr["right"][:, 0], tr["right"][:, 1], "-", color="#222222", lw=0.9, alpha=0.65, zorder=2)
                t_statics.extend([t_lw, t_rw])
                if not periodics[i]:
                    (t_cap,) = ax_t.plot(
                        [tr["left"][-1, 0], tr["right"][-1, 0]],
                        [tr["left"][-1, 1], tr["right"][-1, 1]],
                        "-", color="#222222", lw=1.4, alpha=0.75, zorder=2,
                    )
                    t_statics.append(t_cap)
            obs = tr.get("obstacles", None)
            if obs is not None and len(obs) > 0:
                for ox, oy, orad in obs:
                    op = Circle((ox, oy), orad, fc="#444444", ec="#111111", lw=1.0, alpha=0.85, zorder=2.5)
                    ax_t.add_patch(op)
                    t_statics.append(op)

            t_sfc_tail = PolyCollection(
                [], facecolors=(0.61, 0.35, 0.71, 0.04), edgecolors=(0.61, 0.35, 0.71, 0.24),
                linewidths=0.5, linestyle="--", zorder=3.1,
            )
            ax_t.add_collection(t_sfc_tail)
            t_sfc = PolyCollection(
                [], facecolors=(0.09, 0.75, 0.81, 0.06), edgecolors=(0.05, 0.55, 0.65, 0.35),
                linewidths=0.6, zorder=3.2,
            )
            ax_t.add_collection(t_sfc)
            t_center = None
            if bool(vis_cfg.show_track_spline):
                (t_center,) = ax_t.plot(tr["center"][:, 0], tr["center"][:, 1], ":", color="#7b2cbf", lw=0.9, alpha=0.35, zorder=3.4)
            (t_vis_grad,) = ax_t.plot([], [], "-", color="#32cd32", lw=1.2, zorder=3.6)
            (t_trail,) = ax_t.plot([], [], "-o", color=sh["trail"], lw=1.0, ms=1.6, mew=0, zorder=4.0)
            (t_bspline,) = ax_t.plot([], [], "--", color="#00b4d8", lw=1.1, alpha=0.85, zorder=4.6)
            (t_proj,) = ax_t.plot([], [], ":", color="magenta", lw=0.9, zorder=4.7)
            (t_hz_dots,) = ax_t.plot([], [], "o", color="black", ms=2.2, mew=0, zorder=4.8)
            (t_hz_hue,) = ax_t.plot([], [], "-", color=sh["horizon"], lw=1.4, zorder=5.0)
            (t_hz_other,) = ax_t.plot([], [], "-", color="#ff7f0e", lw=1.0, zorder=5.0)
            (t_hz_accel,) = ax_t.plot([], [], "-", color="#ffd700", lw=1.0, zorder=5.0)
            (t_hz_brake,) = ax_t.plot([], [], "-", color="#d62728", lw=1.0, zorder=5.0)
            (t_tail,) = ax_t.plot([], [], "--o", color=sh["tail"], lw=1.1, ms=2.2, mew=0, alpha=0.9, zorder=5.1)
            (t_fs_trail,) = ax_t.plot([], [], "-", color="#ff0040", lw=1.8, zorder=5.5)
            (t_lidar,) = ax_t.plot([], [], ".", color="#ff1a1a", ms=2.4, mew=0, zorder=7.5)
            t_car = Polygon(car_polygon_points(*init_poses[i]), closed=True, fc=sh["body"], ec="black", lw=1.0, zorder=6.0)
            ax_t.add_patch(t_car)
            t_circles = []
            for cx, cy in get_car_circles(*init_poses[i], cfgs[i]):
                cp = Circle((cx, cy), cfgs[i].circle_radius, fc="none", ec="#17becf", lw=0.9, ls="--", zorder=7.0)
                ax_t.add_patch(cp)
                t_circles.append(cp)

            t_unready_hatch = Rectangle(
                (xlim[0], ylim[0]), track_w, track_h,
                facecolor=(0.88, 0.88, 0.88, 0.45), edgecolor="#777777",
                hatch="///", linewidth=0.0, zorder=8.5, visible=False,
            )
            ax_t.add_patch(t_unready_hatch)

            ax_t.set_xlim(*xlim)
            ax_t.set_ylim(*ylim)
            ax_t.set_aspect("equal", adjustable="box")
            ax_t.grid(True, alpha=0.22)
            ax_t.set_title(f"[{i + 1}] {car_names[i]}", fontsize=8.8, fontweight="bold", color=car_colors[i], pad=3)
            ax_t.tick_params(labelsize=6.5)

            t_artists = [
                t_occ, *t_statics, t_sfc_tail, t_sfc,
                *([t_center] if t_center is not None else []),
                t_vis_grad, t_trail, t_bspline, t_proj,
                t_hz_dots, t_hz_hue, t_hz_other, t_hz_accel, t_hz_brake, t_tail, t_fs_trail,
                t_car, *t_circles, t_lidar, t_unready_hatch,
            ]
            tile_bundle.append({
                "occ": t_occ, "sfc_tail": t_sfc_tail, "sfc": t_sfc, "vis_grad": t_vis_grad, "trail": t_trail,
                "bspline": t_bspline, "proj": t_proj, "hz_dots": t_hz_dots, "hz_hue": t_hz_hue,
                "hz_other": t_hz_other, "hz_accel": t_hz_accel, "hz_brake": t_hz_brake,
                "tail": t_tail, "fs_trail": t_fs_trail, "car": t_car, "circles": t_circles,
                "lidar": t_lidar, "unready_hatch": t_unready_hatch,
            })
            tile_dynamic_artists.extend(t_artists)
            ax_tiles.append(ax_t)

    # --- Bottom Control Bar: Small Mode Button + Color-Coded Car Buttons + Trail-Length TextBox ---
    gs_btns = gs_left[2].subgridspec(1, 2 + n_cars, width_ratios=[0.62, *[1.0] * n_cars, 0.95], wspace=0.05)
    ax_mode_btn = fig.add_subplot(gs_btns[0])
    mode_btn = Button(
        ax_mode_btn,
        "",
        color="#e9ecef" if tiled_enabled else "#f1f3f5",
        hovercolor="#dee2e6" if tiled_enabled else "#f1f3f5",
    )
    mode_btn.label.set_fontsize(7.6)
    mode_btn.label.set_fontweight("bold" if tiled_enabled else "normal")
    mode_btn.label.set_color("#222222" if tiled_enabled else "#777777")

    focus_btns = []
    focus_btn_axes = []
    focus_btn_hatches = []
    for i in range(n_cars):
        ax_fb = fig.add_subplot(gs_btns[1 + i])
        tint = shades_list[i]["tint"]
        btn = Button(ax_fb, f"{i + 1}: {car_names[i]}", color=tint, hovercolor=tint)
        btn.label.set_fontsize(7.6)
        btn.label.set_zorder(5)
        hatch_rect = Rectangle(
            (0.0, 0.0), 1.0, 1.0, transform=ax_fb.transAxes,
            facecolor="none", edgecolor="#222222", hatch="////",
            linewidth=0.0, alpha=0.65, zorder=2, visible=False,
        )
        ax_fb.add_patch(hatch_rect)
        focus_btns.append(btn)
        focus_btn_axes.append(ax_fb)
        focus_btn_hatches.append(hatch_rect)

    ax_trail_box = fig.add_subplot(gs_btns[1 + n_cars])
    trail_box = _SafeTextBox(
        ax_trail_box,
        "",
        initial="",
        color="#ffffff",
        hovercolor="#eef2f6",
        activecolor="#d6e0ec",
    )
    trail_box.text_disp.set_fontsize(7.8)
    trail_ghost = ax_trail_box.text(
        0.06, 0.5, "Trail: all (∞)", transform=ax_trail_box.transAxes,
        va="center", ha="left", fontsize=7.5, color="#888888", style="italic", zorder=3,
    )
    fig._widgets = [mode_btn, *focus_btns, trail_box]

    # --- Right Column: Consolidated Car Legend + 4 Stacked Telemetry Plots (Halved Line Weights) ---
    gs_right = gs[0, 1].subgridspec(5, 1, height_ratios=[0.18, 1.0, 1.0, 0.9, 0.95], hspace=0.14)
    ax_car_legend = fig.add_subplot(gs_right[0])
    ax_car_legend.axis("off")
    car_legend_handles = [
        Line2D([0], [0], color=car_colors[i], lw=1.8, label=car_names[i])
        for i in range(n_cars)
    ]
    ax_car_legend.legend(
        handles=car_legend_handles,
        loc="center",
        ncol=min(n_cars, 4),
        fontsize=7.4,
        frameon=True,
        framealpha=0.9,
    )

    max_t_end = max(max(cfgs[i].dt, n_totals[i] * cfgs[i].dt) for i in range(n_cars))
    max_speed_all = max(cfgs[i].max_speed for i in range(n_cars))
    max_accel_all = max(cfgs[i].max_accel for i in range(n_cars))
    min_brake_all = min(cfgs[i].max_brake for i in range(n_cars))
    max_steer_deg_all = max(np.rad2deg(cfgs[i].max_steer) for i in range(n_cars))
    dt_ms_ref = cfgs[0].dt * 1000.0

    ax_v = fig.add_subplot(gs_right[1])
    v_lines = [ax_v.plot([], [], color=car_colors[i], lw=0.7 * lw_scale)[0] for i in range(n_cars)]
    (vt_focus_line,) = ax_v.plot([], [], color="#555555", ls="--", lw=0.5 * lw_scale, alpha=0.8, label="v_theta (focus)")
    ax_v.axhline(max_speed_all, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_v = ax_v.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_v.set_xlim(0.0, max_t_end)
    ax_v.set_ylim(-0.5, max_speed_all * 1.10)
    ax_v.set_ylabel("Vel [m/s]")
    ax_v.tick_params(labelbottom=False)
    ax_v.grid(True, alpha=0.3)
    ax_v.legend(loc="lower right", fontsize=6.8)

    ax_a = fig.add_subplot(gs_right[2], sharex=ax_v)
    a_lines = [ax_a.plot([], [], color=car_colors[i], lw=0.7 * lw_scale)[0] for i in range(n_cars)]
    (power_focus_line,) = ax_a.plot([], [], color="purple", ls="--", lw=0.45 * lw_scale, alpha=0.8, label="power (focus)")
    ax_a.axhline(0.0, color="gray", ls=":", lw=0.5 * lw_scale)
    ax_a.axhline(min_brake_all, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_a = ax_a.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_a.set_ylim(min_brake_all * 1.15, max_accel_all * 1.15)
    ax_a.set_ylabel("Accel [m/s²]")
    ax_a.tick_params(labelbottom=False)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=6.6)

    ax_delta = fig.add_subplot(gs_right[3], sharex=ax_v)
    steer_lines = [ax_delta.plot([], [], color=car_colors[i], lw=0.7 * lw_scale)[0] for i in range(n_cars)]
    ax_delta.axhline(0.0, color="gray", ls=":", lw=0.5 * lw_scale)
    ax_delta.axhline(max_steer_deg_all, color="red", ls=":", lw=0.5 * lw_scale)
    ax_delta.axhline(-max_steer_deg_all, color="red", ls=":", lw=0.5 * lw_scale)
    cursor_delta = ax_delta.axvline(0, color="red", lw=0.6 * lw_scale)
    ax_delta.set_ylim(-max_steer_deg_all * 1.15, max_steer_deg_all * 1.15)
    ax_delta.set_ylabel("Steer [deg]")
    ax_delta.tick_params(labelbottom=False)
    ax_delta.grid(True, alpha=0.3)

    ax_prof = fig.add_subplot(gs_right[4], sharex=ax_v)
    solve_lines = [
        ax_prof.plot([], [], color=car_colors[i], lw=0.7 * lw_scale, zorder=3.0)[0]
        for i in range(n_cars)
    ]
    dt_cap_line = ax_prof.axhline(dt_ms_ref, color="red", ls=":", lw=0.6 * lw_scale, zorder=4.0, label=f"dt ({dt_ms_ref:.0f} ms)")
    cursor_prof = ax_prof.axvline(0, color="red", lw=0.6 * lw_scale, zorder=5.0)
    ax_prof.set_ylim(0.0, dt_ms_ref * 1.15)
    ax_prof.set_ylabel("Compute [ms]")
    ax_prof.set_xlabel("Time [s]")
    ax_prof.grid(True, alpha=0.3)
    prof_legend = ax_prof.legend(loc="upper right", fontsize=6.5, framealpha=0.88)
    prof_legend.set_zorder(6.0)

    overlay_artists = [
        ov_occ_img, *ov_static_walls, ov_sfc_tail_polys, ov_sfc_polys,
        *([ov_center_line] if ov_center_line is not None else []),
        ov_vis_grad,
        ov_bspline_line, ov_proj_link, ov_lidar_hits, *ov_circle_patches,
        ov_hz_other, ov_hz_accel, ov_hz_brake,
        *ov_trails, *ov_fs_trails, *ov_hz_dots, *ov_hz_hue, *ov_tail_lines, *ov_car_patches,
        ov_legend,
    ]
    common_artists = [
        hud_text,
        *v_lines, vt_focus_line, cursor_v,
        *a_lines, power_focus_line, cursor_a,
        *steer_lines, cursor_delta,
        *solve_lines, dt_cap_line, cursor_prof, prof_legend,
    ]
    all_animated = [*common_artists, *overlay_artists, *tile_dynamic_artists]
    for artist in all_animated:
        artist.set_animated(True)

    play = {
        "frame": 0,
        "paused": False,
        "focus": 0,
        "mode": view_mode,
        "hue_mode": bool(match_car_color),
        "trail_steps": None,
        "last_ready": [-1] * n_cars,
        "last_focus_plotted": -1,
        "btn_unready": None,
        "grid_frames": [-1] * n_cars,
        "ov_grid_car": -1,
        "ov_grid_frame": -1,
    }
    interrupted = {"flag": False}

    def apply_button_unready_styles(unready_flags: list[bool]):
        for i, is_unready in enumerate(unready_flags):
            focus_btn_hatches[i].set_visible(is_unready)
            if is_unready:
                focus_btns[i].label.set_bbox(
                    {"facecolor": shades_list[i]["tint"], "edgecolor": "none", "pad": 1.8}
                )
            else:
                focus_btns[i].label.set_bbox(None)

    def style_buttons():
        mode_btn.label.set_text("Overlay" if play["mode"] == "overlay" else "Separate")
        for i, (btn, ax_fb) in enumerate(zip(focus_btns, focus_btn_axes)):
            is_foc = i == play["focus"]
            col = shades_list[i]["tint"]
            btn.color = col
            btn.hovercolor = col
            ax_fb.set_facecolor(col)
            btn.label.set_fontweight("bold" if is_foc else "normal")
            btn.label.set_color(car_colors[i] if is_foc else shades_list[i]["trail"])
            for spine in ax_fb.spines.values():
                spine.set_edgecolor(car_colors[i] if is_foc else "#adb5bd")
                spine.set_linewidth(2.4 if is_foc else 0.8)
        if play["btn_unready"] is not None:
            apply_button_unready_styles(play["btn_unready"])

    def apply_view_state(redraw: bool = True):
        is_ov = play["mode"] == "overlay"
        ax_map_overlay.set_visible(is_ov)
        for art in overlay_artists:
            art.set_visible(is_ov)
        if tiled_enabled:
            for ax_t in ax_tiles:
                ax_t.set_visible(not is_ov)
            for art in tile_dynamic_artists:
                art.set_visible(not is_ov)

        if is_ov:
            for i in range(n_cars):
                use_hue = True if i != play["focus"] else play["hue_mode"]
                ov_hz_hue[i].set_visible(use_hue)
            ov_hz_other.set_visible(not play["hue_mode"])
            ov_hz_accel.set_visible(not play["hue_mode"])
            ov_hz_brake.set_visible(not play["hue_mode"])
        elif tiled_enabled:
            for i in range(n_cars):
                tb = tile_bundle[i]
                tb["hz_hue"].set_visible(play["hue_mode"])
                tb["hz_other"].set_visible(not play["hue_mode"])
                tb["hz_accel"].set_visible(not play["hue_mode"])
                tb["hz_brake"].set_visible(not play["hue_mode"])

        style_buttons()
        play["last_focus_plotted"] = -1
        play["ov_grid_car"] = -1
        play["btn_unready"] = None
        if redraw:
            fig.canvas.draw()

    def set_focus(idx: int, redraw: bool = True):
        play["focus"] = idx % n_cars
        apply_view_state(redraw=redraw)

    def set_mode(new_mode: str, redraw: bool = True):
        if not tiled_enabled:
            return
        if new_mode in ("overlay", "tiled"):
            play["mode"] = new_mode
            apply_view_state(redraw=redraw)

    def toggle_mode(_event=None):
        if not tiled_enabled:
            return
        set_mode("tiled" if play["mode"] == "overlay" else "overlay", redraw=True)

    def toggle_hue(_event=None):
        play["hue_mode"] = not play["hue_mode"]
        apply_view_state(redraw=True)

    def on_trail_text_change(text: str):
        trail_ghost.set_visible(len(text.strip()) == 0)

    def on_trail_submit(text: str):
        stripped = text.strip()
        trail_ghost.set_visible(len(stripped) == 0)
        if not stripped:
            play["trail_steps"] = None
            return
        try:
            val = int(stripped)
            if val >= 0:
                play["trail_steps"] = val
        except ValueError:
            pass

    if tiled_enabled:
        mode_btn.on_clicked(toggle_mode)
    for i, btn in enumerate(focus_btns):
        btn.on_clicked(lambda _ev, idx=i: set_focus(idx, redraw=True))
    trail_box.on_text_change(on_trail_text_change)
    trail_box.on_submit(on_trail_submit)

    def request_stop_all():
        for s, lv in zip(sources, is_live_list):
            if lv:
                s.request_stop()

    def on_sigint(_sig, _frame):
        interrupted["flag"] = True
        request_stop_all()

    def on_key(event):
        if getattr(trail_box, "capturekeystrokes", False):
            return
        foc = play["focus"]
        n_ready_foc = sources[foc].status()[0] if is_live_list[foc] else n_totals[foc]
        if event.key == " ":
            play["paused"] = not play["paused"]
        elif event.key == "right" and n_ready_foc > 0:
            play["frame"] = min(play["frame"] + 10, n_ready_foc - 1)
        elif event.key == "left" and n_ready_foc > 0:
            play["frame"] = max(play["frame"] - 10, 0)
        elif event.key == "tab":
            set_focus(play["focus"] + 1, redraw=True)
        elif event.key == "m":
            toggle_mode()
        elif event.key == "c":
            toggle_hue()
        elif event.key and event.key.isdigit():
            idx = int(event.key) - 1
            if 0 <= idx < n_cars:
                set_focus(idx, redraw=True)

    def on_close(_event):
        request_stop_all()

    graph_axes = (ax_v, ax_a, ax_delta, ax_prof)
    scrub = {"active": False, "was_paused": False, "last_draw_t": 0.0}

    def _scrub_to_xdata(xdata: float) -> None:
        foc = play["focus"]
        n_ready_foc = sources[foc].status()[0] if is_live_list[foc] else n_totals[foc]
        if n_ready_foc <= 0:
            return
        play["frame"] = int(np.clip(round(float(xdata) / cfgs[foc].dt), 0, n_ready_foc - 1))

    def on_mouse_press(event):
        if event.button != 1 or event.inaxes not in graph_axes or event.xdata is None:
            return
        tb = getattr(fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return
        scrub["was_paused"] = play["paused"]
        scrub["active"] = True
        play["paused"] = True
        scrub["last_draw_t"] = time.perf_counter()
        _scrub_to_xdata(event.xdata)

    def on_mouse_move(event):
        if not scrub["active"]:
            return
        now = time.perf_counter()
        if now - scrub["last_draw_t"] < 0.04:
            return
        if event.inaxes in graph_axes and event.xdata is not None:
            xdata = event.xdata
        elif event.x is not None and event.y is not None:
            xdata = float(ax_v.transData.inverted().transform((event.x, event.y))[0])
        else:
            return
        _scrub_to_xdata(xdata)
        scrub["last_draw_t"] = now

    def on_mouse_release(event):
        if not scrub["active"]:
            return
        if event.inaxes in graph_axes and event.xdata is not None:
            _scrub_to_xdata(event.xdata)
        scrub["active"] = False
        play["paused"] = scrub["was_paused"]

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", on_close)
    fig.canvas.mpl_connect("button_press_event", on_mouse_press)
    fig.canvas.mpl_connect("motion_notify_event", on_mouse_move)
    fig.canvas.mpl_connect("button_release_event", on_mouse_release)

    def sync_grid_for(car_idx: int, target_frame: int, data: dict) -> bool:
        if target_frame == play["grid_frames"][car_idx]:
            return False
        vg = vis_grids[car_idx]
        if target_frame < play["grid_frames"][car_idx]:
            vg.reset()
            vg.mark_footprint_free(*init_poses[car_idx])
            play["grid_frames"][car_idx] = -1
        for k_step in range(play["grid_frames"][car_idx] + 1, target_frame + 1):
            vg.update_from_polar(
                data["lidar_origins"][k_step],
                data["lidar_angles"][k_step],
                data["lidar_ranges"][k_step],
                data["lidar_hits"][k_step],
            )
        play["grid_frames"][car_idx] = target_frame
        return True

    def _compute_vis_grad_segments(
        data: dict, frame_i: int, start_i: int = 0
    ) -> tuple[np.ndarray, np.ndarray, float]:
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

    def _active_artists():
        if play["mode"] == "overlay":
            return tuple([*common_artists, *overlay_artists])
        return tuple([*common_artists, *tile_dynamic_artists])

    apply_view_state(redraw=False)
    fig.canvas.draw()

    def init():
        return _active_artists()

    in_update = {"flag": False}
    reblitting = {"flag": False}

    def update(_tick: int):
        in_update["flag"] = True
        try:
            return _update_inner(_tick)
        finally:
            in_update["flag"] = False

    def _update_inner(_tick: int):
        if interrupted["flag"]:
            plt.close(fig)
            return _active_artists()

        datas = [_read_source_arrays(sources[i], cfgs[i], n_totals[i]) for i in range(n_cars)]
        readys = [d["n_ready"] for d in datas]
        all_done = all(d["done"] for d in datas)
        max_ready = max(readys)
        foc = play["focus"]

        if max_ready == 0:
            errs = [d["err"] for d in datas if d["err"] is not None]
            hud_text.set_text(f"ERROR: {errs[0]}" if errs else f"Generating step 0/{max(n_totals)}...")
            return _active_artists()

        # Update telemetry plots when any car advances or focus changes (halved line weights)
        need_plot_update = (readys != play["last_ready"]) or (foc != play["last_focus_plotted"])
        if need_plot_update:
            peak_ms = 0.0
            for i in range(n_cars):
                nr = readys[i]
                is_foc = i == foc
                lw = (1.0 if is_foc else 0.55) * lw_scale
                alpha = 1.0 if is_foc else 0.72
                if nr > 0:
                    ts = t_alls[i][:nr]
                    d = datas[i]
                    v_lines[i].set_data(ts, d["states"][:nr, 3])
                    a_lines[i].set_data(ts, d["controls"][:nr, 0])
                    steer_lines[i].set_data(ts, np.rad2deg(d["states"][:nr, 4]))
                    solve_lines[i].set_data(ts, d["solve_ms"][:nr])
                    peak_ms = max(peak_ms, float(np.max(d["solve_ms"][:nr])))
                for ln in (v_lines[i], a_lines[i], steer_lines[i], solve_lines[i]):
                    ln.set_linewidth(lw)
                    ln.set_alpha(alpha)

            nr_f = readys[foc]
            if nr_f > 0:
                df = datas[foc]
                ts_f = t_alls[foc][:nr_f]
                vt_focus_line.set_data(ts_f, df["v_theta"][:nr_f])
                vs_f = df["states"][:nr_f, 3]
                power_focus_line.set_data(ts_f, np.minimum(cfgs[foc].max_accel, cfgs[foc].power_to_mass / (vs_f + 0.1)))
            else:
                vt_focus_line.set_data([], [])
                power_focus_line.set_data([], [])

            cur_ymax = ax_prof.get_ylim()[1]
            if peak_ms > 0.95 * cur_ymax:
                ax_prof.set_ylim(0.0, max(dt_ms_ref * 1.15, peak_ms * 1.15))
                fig.canvas.draw()

            play["last_ready"] = list(readys)
            play["last_focus_plotted"] = foc

        # Synchronize viewed tick strictly to the focused car's simulated ticks
        foc_ready = readys[foc]
        frame_view = min(play["frame"], max(0, foc_ready - 1))
        trail_steps = play["trail_steps"]
        t_start = 0 if trail_steps is None else max(0, frame_view - trail_steps)

        unready_flags = [not (foc_ready > 0 and frame_view < readys[i]) for i in range(n_cars)]
        if unready_flags != play["btn_unready"]:
            apply_button_unready_styles(unready_flags)
            play["btn_unready"] = list(unready_flags)
            fig.canvas.draw()

        if play["mode"] == "overlay":
            if foc_ready > 0:
                df = datas[foc]
                changed = sync_grid_for(foc, frame_view, df)
                if changed or play["ov_grid_car"] != foc or play["ov_grid_frame"] != frame_view:
                    ov_occ_img.set_data(vis_grids[foc].to_rgb())
                    play["ov_grid_car"] = foc
                    play["ov_grid_frame"] = frame_view

                sfc_stride_f = 1 if cfgs[foc].sfc_expansion_mode == "polygon_decomp" else 2
                hz_keys_f: set = set()
                if df["sfc_corners"] is not None and df["sfc_corners"].shape[0] > frame_view:
                    hz_v, hz_keys_f = _dedup_sfc_polygons(df["sfc_corners"][frame_view], stride=sfc_stride_f)
                    ov_sfc_polys.set_verts(hz_v)
                else:
                    ov_sfc_polys.set_verts([])
                if df["sfc_tail_corners"] is not None and df["sfc_tail_corners"].shape[0] > frame_view:
                    tl_v, _ = _dedup_sfc_polygons(df["sfc_tail_corners"][frame_view], exclude_keys=hz_keys_f, stride=1)
                    ov_sfc_tail_polys.set_verts(tl_v)
                else:
                    ov_sfc_tail_polys.set_verts([])

                if df["bspline_ctrl"] is not None and df["bspline_ctrl"].shape[0] > frame_view:
                    ctrl_f = df["bspline_ctrl"][frame_view].astype(np.float64)
                    if np.any(ctrl_f != 0.0):
                        pos_b, _, _ = eval_uniform_cubic_bspline_2d(ctrl_f, u_bspline_lists[foc])
                        ov_bspline_line.set_data(pos_b[0], pos_b[1])
                    else:
                        ov_bspline_line.set_data([], [])
                else:
                    ov_bspline_line.set_data([], [])

                vxs, vys, _ = _compute_vis_grad_segments(df, frame_view, start_i=t_start)
                ov_vis_grad.set_data(vxs, vys)

                hit_mask = df["lidar_hits"][frame_view]
                if np.any(hit_mask):
                    ox, oy = df["lidar_origins"][frame_view]
                    ang_h = df["lidar_angles"][frame_view, hit_mask]
                    rng_h = df["lidar_ranges"][frame_view, hit_mask]
                    ov_lidar_hits.set_data(ox + rng_h * np.cos(ang_h), oy + rng_h * np.sin(ang_h))
                else:
                    ov_lidar_hits.set_data([], [])

                xf, yf, psif = df["states"][frame_view, :3]
                xrf, yrf = df["ref_proj"][frame_view]
                ov_proj_link.set_data([xf, xrf], [yf, yrf])
                for cp, (cx, cy) in zip(ov_circle_patches, get_car_circles(xf, yf, psif, cfgs[foc])):
                    cp.set_visible(True)
                    cp.center = (cx, cy)
                    cp.set_radius(cfgs[foc].circle_radius)
            else:
                ov_sfc_polys.set_verts([])
                ov_sfc_tail_polys.set_verts([])
                ov_bspline_line.set_data([], [])
                ov_vis_grad.set_data([], [])
                ov_lidar_hits.set_data([], [])
                ov_proj_link.set_data([], [])
                for cp in ov_circle_patches:
                    cp.set_visible(False)

            for i in range(n_cars):
                if unready_flags[i]:
                    ov_car_patches[i].set_visible(False)
                    ov_trails[i].set_data([], [])
                    ov_fs_trails[i].set_data([], [])
                    ov_hz_dots[i].set_data([], [])
                    ov_hz_hue[i].set_data([], [])
                    ov_tail_lines[i].set_data([], [])
                    if i == foc:
                        ov_hz_brake.set_data([], [])
                        ov_hz_accel.set_data([], [])
                        ov_hz_other.set_data([], [])
                    continue

                d = datas[i]
                xi, yi, psii = d["states"][frame_view, :3]
                ov_car_patches[i].set_visible(True)
                ov_car_patches[i].set_xy(car_polygon_points(xi, yi, psii))
                ov_trails[i].set_data(
                    d["states"][t_start : frame_view + 1, 0],
                    d["states"][t_start : frame_view + 1, 1],
                )
                if frame_view > t_start:
                    ebx, eby = _build_masked_segments(
                        d["states"][t_start : frame_view + 1, 0],
                        d["states"][t_start : frame_view + 1, 1],
                        d["failsafe_mode"][t_start:frame_view] == 2,
                    )
                    ov_fs_trails[i].set_data(ebx, eby)
                else:
                    ov_fs_trails[i].set_data([], [])

                Xp = d["preds"][frame_view]
                ov_hz_dots[i].set_data(Xp[0, :], Xp[1, :])
                if i == foc and not play["hue_mode"]:
                    ov_hz_hue[i].set_data([], [])
                    (bx, by), (ax_s, ay_s), (ox_s, oy_s) = _split_horizon_by_limit(Xp, cfgs[i])
                    ov_hz_brake.set_data(bx, by)
                    ov_hz_accel.set_data(ax_s, ay_s)
                    ov_hz_other.set_data(ox_s, oy_s)
                else:
                    ov_hz_hue[i].set_data(Xp[0, :], Xp[1, :])
                    if i == foc:
                        ov_hz_brake.set_data([], [])
                        ov_hz_accel.set_data([], [])
                        ov_hz_other.set_data([], [])

                cp_arr = d["contingency_preds"]
                if cp_arr is not None and cp_arr.shape[0] > frame_view and np.all(np.isfinite(cp_arr[frame_view, :2, :])):
                    ov_tail_lines[i].set_data(cp_arr[frame_view, 0, :], cp_arr[frame_view, 1, :])
                else:
                    ov_tail_lines[i].set_data([], [])
        elif tiled_enabled:
            for i in range(n_cars):
                tb = tile_bundle[i]
                if unready_flags[i]:
                    tb["sfc"].set_verts([])
                    tb["sfc_tail"].set_verts([])
                    tb["bspline"].set_data([], [])
                    tb["vis_grad"].set_data([], [])
                    tb["lidar"].set_data([], [])
                    tb["proj"].set_data([], [])
                    tb["trail"].set_data([], [])
                    tb["fs_trail"].set_data([], [])
                    tb["hz_dots"].set_data([], [])
                    tb["hz_hue"].set_data([], [])
                    tb["hz_brake"].set_data([], [])
                    tb["hz_accel"].set_data([], [])
                    tb["hz_other"].set_data([], [])
                    tb["tail"].set_data([], [])
                    tb["car"].set_visible(False)
                    for cp in tb["circles"]:
                        cp.set_visible(False)
                    tb["unready_hatch"].set_visible(True)
                    continue

                d = datas[i]
                tb["unready_hatch"].set_visible(False)
                if sync_grid_for(i, frame_view, d):
                    tb["occ"].set_data(vis_grids[i].to_rgb())

                sfc_stride_i = 1 if cfgs[i].sfc_expansion_mode == "polygon_decomp" else 2
                hz_keys_i: set = set()
                if d["sfc_corners"] is not None and d["sfc_corners"].shape[0] > frame_view:
                    hz_v, hz_keys_i = _dedup_sfc_polygons(d["sfc_corners"][frame_view], stride=sfc_stride_i)
                    tb["sfc"].set_verts(hz_v)
                else:
                    tb["sfc"].set_verts([])
                if d["sfc_tail_corners"] is not None and d["sfc_tail_corners"].shape[0] > frame_view:
                    tl_v, _ = _dedup_sfc_polygons(d["sfc_tail_corners"][frame_view], exclude_keys=hz_keys_i, stride=1)
                    tb["sfc_tail"].set_verts(tl_v)
                else:
                    tb["sfc_tail"].set_verts([])

                if d["bspline_ctrl"] is not None and d["bspline_ctrl"].shape[0] > frame_view:
                    ctrl_i = d["bspline_ctrl"][frame_view].astype(np.float64)
                    if np.any(ctrl_i != 0.0):
                        pos_b, _, _ = eval_uniform_cubic_bspline_2d(ctrl_i, u_bspline_lists[i])
                        tb["bspline"].set_data(pos_b[0], pos_b[1])
                    else:
                        tb["bspline"].set_data([], [])
                else:
                    tb["bspline"].set_data([], [])

                vxs, vys, _ = _compute_vis_grad_segments(d, frame_view, start_i=t_start)
                tb["vis_grad"].set_data(vxs, vys)

                hit_mask = d["lidar_hits"][frame_view]
                if np.any(hit_mask):
                    ox, oy = d["lidar_origins"][frame_view]
                    ang_h = d["lidar_angles"][frame_view, hit_mask]
                    rng_h = d["lidar_ranges"][frame_view, hit_mask]
                    tb["lidar"].set_data(ox + rng_h * np.cos(ang_h), oy + rng_h * np.sin(ang_h))
                else:
                    tb["lidar"].set_data([], [])

                xi, yi, psii = d["states"][frame_view, :3]
                xri, yri = d["ref_proj"][frame_view]
                tb["car"].set_visible(True)
                tb["car"].set_xy(car_polygon_points(xi, yi, psii))
                tb["proj"].set_data([xi, xri], [yi, yri])
                for cp, (cx, cy) in zip(tb["circles"], get_car_circles(xi, yi, psii, cfgs[i])):
                    cp.set_visible(True)
                    cp.center = (cx, cy)
                tb["trail"].set_data(
                    d["states"][t_start : frame_view + 1, 0],
                    d["states"][t_start : frame_view + 1, 1],
                )
                if frame_view > t_start:
                    ebx, eby = _build_masked_segments(
                        d["states"][t_start : frame_view + 1, 0],
                        d["states"][t_start : frame_view + 1, 1],
                        d["failsafe_mode"][t_start:frame_view] == 2,
                    )
                    tb["fs_trail"].set_data(ebx, eby)
                else:
                    tb["fs_trail"].set_data([], [])

                Xp = d["preds"][frame_view]
                tb["hz_dots"].set_data(Xp[0, :], Xp[1, :])
                if play["hue_mode"]:
                    tb["hz_hue"].set_data(Xp[0, :], Xp[1, :])
                    tb["hz_brake"].set_data([], [])
                    tb["hz_accel"].set_data([], [])
                    tb["hz_other"].set_data([], [])
                else:
                    tb["hz_hue"].set_data([], [])
                    (bx, by), (ax_s, ay_s), (ox_s, oy_s) = _split_horizon_by_limit(Xp, cfgs[i])
                    tb["hz_brake"].set_data(bx, by)
                    tb["hz_accel"].set_data(ax_s, ay_s)
                    tb["hz_other"].set_data(ox_s, oy_s)

                cp_arr = d["contingency_preds"]
                if cp_arr is not None and cp_arr.shape[0] > frame_view and np.all(np.isfinite(cp_arr[frame_view, :2, :])):
                    tb["tail"].set_data(cp_arr[frame_view, 0, :], cp_arr[frame_view, 1, :])
                else:
                    tb["tail"].set_data([], [])

        # Update cursors & chunked-by-car HUD (2 cars per row)
        t_now = t_alls[foc][frame_view] if foc_ready > 0 else 0.0
        for cur in (cursor_v, cursor_a, cursor_delta, cursor_prof):
            cur.set_xdata([t_now, t_now])

        gen_tag = "" if all_done else f" | LIVE {min(readys)}/{max(n_totals)}"
        if play["paused"]:
            gen_tag += " [PAUSED]"
        if foc_ready > 0:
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
                strip_parts.append(
                    f"[{i + 1}] {car_names[i]}: pending ({readys[i]}/{frame_view + 1})"
                )
        car_rows = ["  |  ".join(strip_parts[j : j + 2]) for j in range(0, len(strip_parts), 2)]
        hud_text.set_text("\n".join([line1, *car_rows]))

        if not play["paused"]:
            if frame_view < foc_ready - 1:
                play["frame"] = frame_view + 1
            elif datas[foc]["done"] and foc_ready > 0:
                play["frame"] = 0

        return _active_artists()

    anim = FuncAnimation(
        fig, update, init_func=init, frames=itertools.count(),
        interval=int(cfgs[0].dt * 1000), blit=True, cache_frame_data=False,
    )

    def _on_canvas_draw(_event):
        if hasattr(anim, "_blit_cache"):
            anim._blit_cache.clear()
        if in_update["flag"] or reblitting["flag"]:
            return
        reblitting["flag"] = True
        try:
            artists = anim._drawn_artists if getattr(anim, "_drawn_artists", None) else _active_artists()
            anim._blit_draw(artists)
        finally:
            reblitting["flag"] = False

    fig.canvas.mpl_connect("draw_event", _on_canvas_draw)

    fig._compare_ctrl = {
        "set_mode": set_mode,
        "set_focus": set_focus,
        "toggle_mode": toggle_mode,
        "toggle_hue": toggle_hue,
        "on_trail_text_change": on_trail_text_change,
        "on_trail_submit": on_trail_submit,
        "on_trail_change": on_trail_submit,
        "on_mouse_press": on_mouse_press,
        "on_mouse_move": on_mouse_move,
        "on_mouse_release": on_mouse_release,
        "init": init,
        "update": update,
        "play": play,
        "hud_text": hud_text,
        "focus_btn_hatches": focus_btn_hatches,
        "focus_btns": focus_btns,
        "trail_box": trail_box,
        "trail_ghost": trail_ghost,
        "ov_car_patches": ov_car_patches,
        "ov_trails": ov_trails,
        "ov_vis_grad": ov_vis_grad,
        "ov_static_walls": ov_static_walls,
        "ov_center_line": ov_center_line,
        "ax_car_legend": ax_car_legend,
        "ax_v": ax_v,
        "ax_a": ax_a,
        "ax_delta": ax_delta,
        "ax_prof": ax_prof,
        "v_lines": v_lines,
        "a_lines": a_lines,
        "steer_lines": steer_lines,
        "solve_lines": solve_lines,
        "tile_bundle": tile_bundle,
        "tiled_enabled": tiled_enabled,
        "anim": anim,
    }

    prev_sigint = None
    try:
        prev_sigint = signal.signal(signal.SIGINT, on_sigint)
    except ValueError:
        pass

    try:
        plt.show()
    except KeyboardInterrupt:
        request_stop_all()
        plt.close(fig)
    finally:
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
    return anim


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 7 Live & Resumable Zero-Rebuild MPCC Visualizer")
    parser.add_argument("--load", type=str, default=None, help="Load & resume simulation from .npz file")
    parser.add_argument("--save", type=str, default=None, help="Save checkpoints to .npz path (default: sim_save.npz or --load path)")
    parser.add_argument("--no-save", action="store_true", help="Disable checkpoint saving")
    parser.add_argument("--no-resume", action="store_true", help="View a loaded file without generating more steps")
    parser.add_argument("--track", type=str, default=None, help="Track type: wide_circuit, blind_loop, dead_end, rectangle, figure8")
    parser.add_argument("--obstacles", action="store_true", help="Enable interior circular obstacles on wide_circuit")
    parser.add_argument("--duration", type=float, default=None, help="Target simulation duration [s] (can extend a loaded run)")
    parser.add_argument("--save-every", type=int, default=10, help="Checkpoint interval in simulation steps")
    parser.add_argument("--event-log", type=str, default=None, help="Path for simulation event text log")
    parser.add_argument("--no-event-log", action="store_true", help="Disable simulation event text log")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare 2+ saved .npz checkpoints side-by-side")
    parser.add_argument("--compare-preset", choices=["sfc", "sfc_poly", "sfc_algo", "smooth", "wall", "vis", "tail"], default=None, help="Run a live multi-car A/B comparison preset")
    parser.add_argument("--car", action="append", default=None, help="Repeatable car override for live comparison, e.g. 'name=With SFC,use_sfcs=true'")
    parser.add_argument("--view-mode", choices=["overlay", "tiled"], default="overlay", help="Initial comparison view mode")
    parser.add_argument("--enable-tiled-view", action="store_true", help="Enable deprecated separate-world tiled comparison view")
    parser.add_argument("--show-track-outline", action="store_true", help="Show ground-truth track walls on the map")
    parser.add_argument("--show-track-spline", action="store_true", help="Show ground-truth track centerline spline on the map")
    parser.add_argument("--match-car-color", action="store_true", help="Match driven trail and MPC horizon hue to each car's color")
    parser.add_argument("--kamm", action="store_true", help="Show Kamm's circle panel (single-car mode)")
    parser.add_argument("--graph-line-width", type=float, default=None, help="Base telemetry graph line width in pt (default from VisualConfig)")
    args = parser.parse_args()

    visual = VisualConfig()
    if args.enable_tiled_view:
        visual.enable_tiled_view = True
    if args.show_track_outline:
        visual.show_track_outline = True
    if args.show_track_spline:
        visual.show_track_spline = True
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
        animate_comparison(
            comp_sources,
            view_mode=args.view_mode,
            match_car_color=True if not args.view_mode == "tiled" else visual.match_path_color_to_car,
            show_kamm_circle=visual.show_kamm_circle,
            enable_tiled_view=visual.enable_tiled_view,
            visual=visual,
        )
        _print_comparison_summary(comp_sources)
    elif args.compare_preset or args.car:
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
            animate_comparison(
                bufs,
                view_mode=args.view_mode,
                match_car_color=True if args.view_mode == "overlay" else visual.match_path_color_to_car,
                show_kamm_circle=visual.show_kamm_circle,
                enable_tiled_view=visual.enable_tiled_view,
                visual=visual,
            )
        except KeyboardInterrupt:
            print("\nInterrupted by user; saving checkpoints...")
        finally:
            for b in bufs:
                b.request_stop()
            for w in workers:
                w.join(timeout=5.0)
        _print_comparison_summary([b.to_dict() for b in bufs])
    else:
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
            animate_results(
                buf,
                show_kamm_circle=visual.show_kamm_circle,
                match_car_color=True if args.match_car_color else None,
                visual=visual,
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
