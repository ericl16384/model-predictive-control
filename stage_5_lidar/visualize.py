"""
Stage 5 Visualization: Live-Streaming & Playback 2D Track + Log-Odds Occupancy Grid
(Grayscale with Green Free / Red Blocked Tints) + Current LiDAR Intersections +
Two-Color Known-Free / Remaining Spline + 3-Circle Footprint + MPCC Horizon, Telemetry,
and optional Kamm's Circle.
Depends on `config.py`, `world.py`, `sim.py`, and `save_load.py`.
"""

import argparse
import itertools
import signal
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon
from matplotlib.gridspec import GridSpec

from config import SimConfig
from save_load import LiveSimBuffer
from sim import get_car_circles, start_live_simulation
from world import OccupancyGrid

FAILSAFE_LABELS = {0: "NOMINAL", 1: "SHIFTED", 2: "EBRAKE"}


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


def _extract_spline_segment(
    center: np.ndarray,
    s_center: np.ndarray,
    s_start: float,
    s_end: float,
    track_len: float,
    periodic: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (xs, ys) along `center` for arc-length interval [s_start, s_end]."""
    span = s_end - s_start
    if span <= 1e-6:
        return np.empty(0), np.empty(0)
    if periodic and span >= track_len - 1e-6:
        return center[:, 0], center[:, 1]

    def slice_linear(a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
        a = float(np.clip(a, 0.0, track_len))
        b = float(np.clip(b, 0.0, track_len))
        if b <= a + 1e-6:
            return np.empty(0), np.empty(0)
        mask = (s_center > a) & (s_center < b)
        x0 = np.interp(a, s_center, center[:, 0])
        y0 = np.interp(a, s_center, center[:, 1])
        x1 = np.interp(b, s_center, center[:, 0])
        y1 = np.interp(b, s_center, center[:, 1])
        xs = np.concatenate(([x0], center[mask, 0], [x1]))
        ys = np.concatenate(([y0], center[mask, 1], [y1]))
        return xs, ys

    if not periodic:
        return slice_linear(s_start, s_end)

    a_mod = s_start % track_len
    b_mod = s_end % track_len
    if a_mod < b_mod:
        return slice_linear(a_mod, b_mod)
    xs1, ys1 = slice_linear(a_mod, track_len)
    xs2, ys2 = slice_linear(0.0, b_mod)
    return np.concatenate([xs1, xs2]), np.concatenate([ys1, ys2])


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
    seg_d = np.hypot(np.diff(center[:, 0]), np.diff(center[:, 1]))
    s_raw = np.concatenate(([0.0], np.cumsum(seg_d)))
    s_center = s_raw * (track_len / s_raw[-1]) if s_raw[-1] > 0 else s_raw

    a_fric = cfg.mu * cfg.g
    max_steer_deg = np.rad2deg(cfg.max_steer)

    # Local occupancy grid replayed in sync with the active playback frame
    vis_grid = OccupancyGrid.from_track(cfg, track)
    vis_grid.mark_footprint_free(*init_pose)

    fig = plt.figure(figsize=(14, 8), layout="constrained")
    fig.canvas.manager.set_window_title(f"Stage 5: LiDAR Log-Odds Grid + MPCC ({cfg.track_type})")
    gs = GridSpec(6, 2, width_ratios=[1.7, 1.0], figure=fig)

    # Left column: Occupancy Grid + Walls + Two-Color Spline + Current LiDAR Hits + 3-Circle Footprint
    ax_map = fig.add_subplot(gs[0:3, 0] if show_kamm_circle else gs[:, 0])
    occ_img = ax_map.imshow(
        vis_grid.to_rgb(),
        origin="lower",
        extent=vis_grid.extent,
        interpolation="nearest",
        zorder=1,
    )

    # All map overlays placed in `all_artists` so blitting draws them on top of `occ_img`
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

    (spline_rest_line,) = ax_map.plot(
        center[:, 0], center[:, 1], "--", color="#7b2cbf", lw=1.6, zorder=3, label="Spline (beyond frontier)"
    )
    (spline_vis_line,) = ax_map.plot(
        [], [], "-", color="#ffd700", lw=2.6, zorder=3.5, label="Known-free spline"
    )
    (trail_line,) = ax_map.plot([], [], "-", color="#1f77b4", lw=2.0, zorder=4, label="Driven")
    (horizon_line,) = ax_map.plot([], [], "-o", color="#ff7f0e", lw=2.0, ms=3, zorder=5, label="MPCC horizon")
    (proj_link,) = ax_map.plot([], [], ":", color="magenta", lw=1.0, zorder=5)
    (proj_dot,) = ax_map.plot([], [], "o", color="magenta", ms=4, zorder=6)
    (lidar_hits_plot,) = ax_map.plot([], [], ".", color="#ff1a1a", ms=3.2, mew=0, zorder=7, label="LiDAR hits")

    car_patch = Polygon(car_polygon_points(*init_pose), closed=True, fc="#2ca02c", ec="black", lw=1.2, zorder=6)
    ax_map.add_patch(car_patch)

    circle_patches = []
    for idx, (cx, cy) in enumerate(get_car_circles(*init_pose, cfg)):
        cp = Circle(
            (cx, cy), cfg.circle_radius, fc="none", ec="#17becf", lw=1.2, ls="--", zorder=7,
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
    map_legend = ax_map.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.88)
    map_legend.set_zorder(9)
    hud_text = ax_map.text(
        0.02, 0.97, "", transform=ax_map.transAxes, va="top", family="monospace", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.82),
        zorder=9,
    )

    # Right column: Speed (v vs v_theta), Steering Angle, Acceleration + Power Curve
    t_end = max(cfg.dt, n_total * cfg.dt)
    ax_v = fig.add_subplot(gs[0:2, 1])
    (v_line,) = ax_v.plot([], [], color="#1f77b4", lw=1.5, label="v")
    (vt_line,) = ax_v.plot([], [], color="#ff7f0e", ls="--", lw=1.3, label="v_theta")
    cursor_v = ax_v.axvline(0, color="red", lw=1.0)
    ax_v.set_xlim(0.0, t_end)
    ax_v.set_ylim(-0.5, cfg.max_speed * 1.05)
    ax_v.set_ylabel("Speed [m/s]")
    ax_v.tick_params(labelbottom=False)
    ax_v.grid(True, alpha=0.3)
    ax_v.legend(loc="lower right", fontsize=8)

    ax_delta = fig.add_subplot(gs[2:4, 1], sharex=ax_v)
    (steer_line,) = ax_delta.plot([], [], color="#2ca02c", lw=1.5, label="delta")
    ax_delta.axhline(max_steer_deg, color="red", ls=":", lw=1.0)
    ax_delta.axhline(-max_steer_deg, color="red", ls=":", lw=1.0)
    cursor_delta = ax_delta.axvline(0, color="red", lw=1.0)
    ax_delta.set_ylim(-max_steer_deg * 1.15, max_steer_deg * 1.15)
    ax_delta.set_ylabel("Steer [deg]")
    ax_delta.tick_params(labelbottom=False)
    ax_delta.grid(True, alpha=0.3)

    ax_a = fig.add_subplot(gs[4:6, 1], sharex=ax_v)
    (a_line,) = ax_a.plot([], [], color="#d62728", lw=1.5, label="a_long")
    (power_line,) = ax_a.plot([], [], color="purple", ls="--", lw=1.0, label="power limit")
    ax_a.axhline(cfg.max_brake, color="red", ls=":", lw=1.0)
    cursor_a = ax_a.axvline(0, color="red", lw=1.0)
    ax_a.set_ylim(cfg.max_brake * 1.15, cfg.max_accel * 1.15)
    ax_a.set_ylabel("Accel [m/s²]")
    ax_a.set_xlabel("Time [s]")
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=8)

    # Optional bottom-left: Live Kamm's Circle (G-G Diagram)
    gg_all_line = None
    gg_trail = None
    gg_dot = None
    if show_kamm_circle:
        ax_gg = fig.add_subplot(gs[3:5, 0])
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

    # Strict bottom-to-top draw order for blitting so overlays & legend stay above `occ_img`
    map_artists = [occ_img, left_wall_line, right_wall_line]
    if cap_wall_line is not None:
        map_artists.append(cap_wall_line)
    map_artists.extend([
        spline_rest_line, spline_vis_line, trail_line, proj_link, horizon_line,
        proj_dot, car_patch, *circle_patches, lidar_hits_plot, map_legend, hud_text,
    ])
    all_artists = [
        *map_artists,
        v_line, vt_line, steer_line, a_line, power_line,
        cursor_v, cursor_delta, cursor_a,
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
            theta = source.theta
            theta_frontier = source.theta_frontier
            progress = source.progress
            ref_proj = source.ref_proj
            preds = source.predictions
            a_lat = source.a_lat
            solve_ms = source.solve_times_ms
            d_visible = source.d_visible
            min_clearance = source.min_clearance
            failsafe_mode = source.failsafe_mode
            lidar_origins = source.lidar_origins
            lidar_angles = source.lidar_angles
            lidar_ranges = source.lidar_ranges
            lidar_hits = source.lidar_hits
            mapped_free_area = source.mapped_free_area
        else:
            n_ready, done, err = n_total, True, None
            states = source["states"]
            controls = source["controls"]
            v_theta = source["v_theta"]
            theta = source["theta"]
            theta_frontier = source["theta_frontier"]
            progress = source["progress"]
            ref_proj = source["ref_proj"]
            preds = source["predictions"]
            a_lat = source["a_lat"]
            solve_ms = source["solve_times_ms"]
            d_visible = source["d_visible"]
            min_clearance = source["min_clearance"]
            failsafe_mode = source["failsafe_mode"]
            lidar_origins = source["lidar_origins"]
            lidar_angles = source["lidar_angles"]
            lidar_ranges = source["lidar_ranges"]
            lidar_hits = source["lidar_hits"]
            mapped_free_area = source["mapped_free_area"]

        if n_ready == 0:
            status_msg = f"ERROR: {err}" if err else f"Generating step 0/{n_total}..."
            hud_text.set_text(status_msg)
            return all_artists_tuple

        if n_ready != play["last_plotted"]:
            ts = t_all[:n_ready]
            vs = states[:n_ready, 3]
            v_line.set_data(ts, vs)
            vt_line.set_data(ts, v_theta[:n_ready])
            steer_line.set_data(ts, np.rad2deg(states[:n_ready, 4]))
            a_line.set_data(ts, controls[:n_ready, 0])
            power_line.set_data(ts, np.minimum(cfg.max_accel, cfg.power_to_mass / (vs + 0.1)))
            if show_kamm_circle:
                gg_all_line.set_data(a_lat[:n_ready], controls[:n_ready, 0])
            play["last_plotted"] = n_ready

        frame = min(play["frame"], n_ready - 1)
        sync_vis_grid(frame, lidar_origins, lidar_angles, lidar_ranges, lidar_hits)

        x, y, psi, v, _ = states[frame]
        xr, yr = ref_proj[frame]
        a_long_f = controls[frame, 0]

        # Highlight known-free spline segment [theta, theta_frontier] in yellow
        vis_x, vis_y = _extract_spline_segment(
            center, s_center, float(theta[frame]), float(theta_frontier[frame]), track_len, periodic
        )
        spline_vis_line.set_data(vis_x, vis_y)

        # Current-tick LiDAR ray intersection points only (not historical)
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
        horizon_line.set_data(preds[frame, 0, :], preds[frame, 1, :])
        proj_dot.set_data([xr], [yr])
        proj_link.set_data([x, xr], [y, yr])

        t_now = t_all[frame]
        cursor_v.set_xdata([t_now, t_now])
        cursor_delta.set_xdata([t_now, t_now])
        cursor_a.set_xdata([t_now, t_now])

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
        hud_text.set_text(
            f"t = {t_now:4.1f} s | v = {v:4.2f} m/s | {dist_str} | frontier = {d_visible[frame]:4.1f} m{gen_tag}\n"
            f"|a| = {a_tot:4.2f}/{a_fric:.2f} | clr = {min_clearance[frame]:+5.2f} m | "
            f"free = {mapped_free_area[frame]:5.0f} m² | mode = {fs_label} | solve = {solve_ms[frame]:4.1f} ms"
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
    parser = argparse.ArgumentParser(description="Stage 5 Live & Resumable LiDAR + MPCC Visualizer")
    parser.add_argument("--load", type=str, default=None, help="Load & resume simulation from .npz file")
    parser.add_argument("--save", type=str, default=None, help="Save checkpoints to .npz path (default: sim_save.npz or --load path)")
    parser.add_argument("--no-save", action="store_true", help="Disable checkpoint saving")
    parser.add_argument("--no-resume", action="store_true", help="View a loaded file without generating more steps")
    parser.add_argument("--track", type=str, default=None, help="Track type: blind_loop, dead_end, rectangle, figure8")
    parser.add_argument("--duration", type=float, default=None, help="Target simulation duration [s] (can extend a loaded run)")
    parser.add_argument("--save-every", type=int, default=10, help="Checkpoint interval in simulation steps")
    parser.add_argument("--kamm", action="store_true", help="Show Kamm's circle panel")
    args = parser.parse_args()

    cfg = SimConfig()
    if args.track is not None:
        cfg.track_type = args.track

    save_path = None if args.no_save else (args.save or args.load or "sim_save.npz")
    buf, worker = start_live_simulation(
        cfg=cfg,
        save_path=save_path,
        resume_from=args.load,
        target_duration=args.duration,
        save_every=args.save_every,
        generate=not args.no_resume,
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
            f"Mean solve: {np.mean(res['solve_times_ms']):.2f} ms"
        )