"""
Stage 7 Visualization: Live-Streaming & Playback 2D Track + Conservative Wedge-Rasterized
Log-Odds Occupancy Grid + Per-Knot Oriented-Rectangle SFCs + Local Min-Curvature B-Spline +
Active Perception Visibility Gradient + Current LiDAR Hits + 3-Circle Footprint +
Color-Coded MPCC Horizon, 4-Panel Telemetry (Velocity + v_cap(theta_0), Color-Coded Acceleration,
Steering, Stacked Compute-Time Profiler incl. Plan/SFC), and optional Kamm's Circle.
Depends on `config.py`, `world.py`, `sim.py`, and `save_load.py`.
"""

import argparse
import itertools
import signal
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, Polygon
from matplotlib.gridspec import GridSpec

from config import SimConfig
from save_load import LiveSimBuffer
from sim import get_car_circles, start_live_simulation
from world import OccupancyGrid, eval_uniform_cubic_bspline_2d

FAILSAFE_LABELS = {0: "NOMINAL", 1: "SHIFTED", 2: "FAILSAFE_BRAKE"}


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


def animate_results(source: dict | LiveSimBuffer, show_kamm_circle: bool = False) -> None:
    is_live = isinstance(source, LiveSimBuffer)
    cfg: SimConfig = source.cfg if is_live else source["cfg"]
    track = source.track if is_live else source["track"]
    periodic = source.periodic if is_live else source["periodic"]
    track_len = source.track_length if is_live else source["track_length"]
    n_total = source.n_steps if is_live else len(source["time"])
    t_all = source.time if is_live else source["time"]
    init_pose = source.states[0, :3] if is_live else source["states"][0, :3]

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

    if show_kamm_circle:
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

    (left_wall_line,) = ax_map.plot(
        left_wall[:, 0], left_wall[:, 1], "-", color="#222222", lw=1.1, alpha=0.65, zorder=2, label="True walls"
    )
    (right_wall_line,) = ax_map.plot(
        right_wall[:, 0], right_wall[:, 1], "-", color="#222222", lw=1.1, alpha=0.65, zorder=2
    )
    cap_wall_line = None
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

    # Stage 7: Per-knot oriented-rectangle Safe Flight Corridors (SFCs)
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
    if show_kamm_circle:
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
    (v_line,) = ax_v.plot([], [], color="#1f77b4", lw=1.5, label="v")
    (vt_line,) = ax_v.plot([], [], color="#ff7f0e", ls="--", lw=1.2, label="v_theta")
    (vcap_line,) = ax_v.plot([], [], color="#b22222", ls="-.", lw=1.3, label="v_cap(0)")
    ax_v.axhline(cfg.max_speed, color="red", ls=":", lw=1.0)
    cursor_v = ax_v.axvline(0, color="red", lw=1.0)
    ax_v.set_xlim(0.0, t_end)
    ax_v.set_ylim(-0.5, cfg.max_speed * 1.10)
    ax_v.set_ylabel("Vel [m/s]")
    ax_v.tick_params(labelbottom=False)
    ax_v.grid(True, alpha=0.3)
    ax_v.legend(loc="lower right", fontsize=7.2, ncol=3)

    # 2. Acceleration (color-coded to match MPC horizon)
    ax_a = fig.add_subplot(gs_right[1], sharex=ax_v)
    (a_other_line,) = ax_a.plot([], [], color="#ff7f0e", lw=1.6, zorder=3.0, label="a: other")
    (a_accel_line,) = ax_a.plot([], [], color="#ffd700", lw=1.6, zorder=3.1, label="a: fric+accel")
    (a_brake_line,) = ax_a.plot([], [], color="#d62728", lw=1.6, zorder=3.2, label="a: fric+brake")
    (power_line,) = ax_a.plot([], [], color="purple", ls="--", lw=1.0, zorder=2.5, label="power limit")
    ax_a.axhline(0.0, color="gray", ls=":", lw=1.0, zorder=1.5)
    ax_a.axhline(cfg.max_brake, color="red", ls=":", lw=1.0, zorder=1.5)
    cursor_a = ax_a.axvline(0, color="red", lw=1.0, zorder=5.0)
    ax_a.set_ylim(cfg.max_brake * 1.15, cfg.max_accel * 1.15)
    ax_a.set_ylabel("Accel [m/s²]")
    ax_a.tick_params(labelbottom=False)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=7.0, ncol=2, framealpha=0.85)

    # 3. Steering
    ax_delta = fig.add_subplot(gs_right[2], sharex=ax_v)
    (steer_line,) = ax_delta.plot([], [], color="#2ca02c", lw=1.5, label="delta")
    ax_delta.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax_delta.axhline(max_steer_deg, color="red", ls=":", lw=1.0)
    ax_delta.axhline(-max_steer_deg, color="red", ls=":", lw=1.0)
    cursor_delta = ax_delta.axvline(0, color="red", lw=1.0)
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

    dt_cap_line = ax_prof.axhline(dt_ms, color="red", ls=":", lw=1.2, zorder=4.0, label=f"dt ({dt_ms:.0f} ms)")
    cursor_prof = ax_prof.axvline(0, color="red", lw=1.0, zorder=5.0)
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
    if show_kamm_circle and ax_gg is not None:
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

    map_artists = [occ_img, left_wall_line, right_wall_line]
    if cap_wall_line is not None:
        map_artists.append(cap_wall_line)
    map_artists.extend(obstacle_patches)
    map_artists.extend([
        sfc_polys,
        vis_grad_line,
        trail_line,
        spline_rest_line,
        local_bspline_line,
        proj_link,
        horizon_dots_line,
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
    if show_kamm_circle:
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

    def on_key(event):
        n_ready = source.status()[0] if is_live else n_total
        if event.key == " ":
            play["paused"] = not play["paused"]
        elif event.key == "right" and n_ready > 0:
            play["frame"] = min(play["frame"] + 10, n_ready - 1)
        elif event.key == "left" and n_ready > 0:
            play["frame"] = max(play["frame"] - 10, 0)

    def on_close(_event):
        if is_live:
            source.request_stop()

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", on_close)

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

    def update(_tick: int):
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

        # Stage 7 map overlays: SFC rectangles, local min-curvature B-spline, visibility gradient
        if sfc_corners_arr is not None and sfc_corners_arr.shape[0] > frame:
            # Show every 2nd knot's SFC to keep visual clutter low while displaying the full corridor
            sfc_f = sfc_corners_arr[frame, ::2]
            sfc_polys.set_verts(sfc_f)
        else:
            sfc_polys.set_verts([])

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
    parser.add_argument("--kamm", action="store_true", help="Show Kamm's circle panel")
    args = parser.parse_args()

    cfg = SimConfig()
    if args.track is not None:
        cfg.track_type = args.track
    if args.obstacles:
        cfg.add_obstacles = True
    if args.no_event_log:
        cfg.enable_event_log = False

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
        animate_results(buf, show_kamm_circle=args.kamm)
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
