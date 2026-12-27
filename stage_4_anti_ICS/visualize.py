"""
Stage 4 Visualization: 2D Track + 3-Circle Footprint + Live LOS Frontier & MPCC Horizon,
Telemetry (v vs v_theta, steer, accel + power curve), and optional Live Kamm's Circle (G-G).
Depends on `config.py` and `sim.py`.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon
from matplotlib.gridspec import GridSpec

from config import SimConfig
from sim import get_car_circles, run_simulation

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


def animate_results(res: dict, show_kamm_circle: bool = False) -> None:
    cfg: SimConfig = res["cfg"]
    t = res["time"]
    track = res["track"]
    center, left_wall, right_wall = track["center"], track["left"], track["right"]
    periodic = res["periodic"]
    track_len = res["track_length"]
    states = res["states"]
    controls = res["controls"]
    v_theta = res["v_theta"]
    progress = res["progress"]
    ref_proj = res["ref_proj"]
    preds = res["predictions"]
    a_lat = res["a_lat"]
    a_long = controls[:, 0]
    solve_ms = res["solve_times_ms"]
    frontier_xy = res["frontier_xy"]
    d_visible = res["d_visible"]
    min_clearance = res["min_clearance"]
    failsafe_mode = res["failsafe_mode"]
    a_fric = cfg.mu * cfg.g

    fig = plt.figure(figsize=(14, 8), layout="constrained")
    fig.canvas.manager.set_window_title(f"Stage 4: Anti-ICS MPCC + 3-Circle Footprint ({cfg.track_type})")
    gs = GridSpec(6, 2, width_ratios=[1.7, 1.0], figure=fig)

    # Left column: 2D Track + Corridor + 3-Circle Footprint + Live LOS Frontier & Horizon
    ax_map = fig.add_subplot(gs[0:3, 0] if show_kamm_circle else gs[:, 0])
    ax_map.plot(center[:, 0], center[:, 1], "--", color="gray", lw=1.2, label="Centerline")
    ax_map.plot(left_wall[:, 0], left_wall[:, 1], "-", color="#d62728", lw=1.2, alpha=0.75, label="Corridor")
    ax_map.plot(right_wall[:, 0], right_wall[:, 1], "-", color="#d62728", lw=1.2, alpha=0.75)
    if not periodic:
        ax_map.plot(
            [left_wall[-1, 0], right_wall[-1, 0]],
            [left_wall[-1, 1], right_wall[-1, 1]],
            "-", color="#d62728", lw=2.2,
        )

    (trail_line,) = ax_map.plot([], [], "-", color="#1f77b4", lw=2.0, label="Driven")
    (horizon_line,) = ax_map.plot([], [], "-o", color="#ff7f0e", lw=2.0, ms=3, label="MPCC horizon")
    (los_line,) = ax_map.plot([], [], "-.", color="#17becf", lw=1.6, alpha=0.9, label="LOS sightline")
    (frontier_dot,) = ax_map.plot([], [], "*", color="#e377c2", mec="black", mew=0.6, ms=10, zorder=7, label="LOS frontier")
    (proj_link,) = ax_map.plot([], [], ":", color="magenta", lw=1.0)
    (proj_dot,) = ax_map.plot([], [], "o", color="magenta", ms=4, zorder=6)

    car_patch = Polygon(car_polygon_points(*states[0, :3]), closed=True, fc="#2ca02c", ec="black", lw=1.2, zorder=5)
    ax_map.add_patch(car_patch)

    init_circles = get_car_circles(*states[0, :3], cfg)
    circle_patches = []
    for idx, (cx, cy) in enumerate(init_circles):
        cp = Circle(
            (cx, cy), cfg.circle_radius, fc="none", ec="#17becf", lw=1.2, ls="--", zorder=6,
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
    ax_map.grid(True, alpha=0.3)
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")
    ax_map.legend(loc="upper right", fontsize=7.5, ncol=2)
    hud_text = ax_map.text(0.02, 0.97, "", transform=ax_map.transAxes, va="top", family="monospace", fontsize=8.2)

    # Right column: Speed (v vs v_theta), Steering Angle, Acceleration + Power Curve
    ax_v = fig.add_subplot(gs[0:2, 1])
    ax_v.plot(t, states[:-1, 3], color="#1f77b4", lw=1.5, label="v")
    ax_v.plot(t, v_theta, color="#ff7f0e", ls="--", lw=1.3, label="v_theta")
    cursor_v = ax_v.axvline(0, color="red", lw=1.0)
    ax_v.set_ylabel("Speed [m/s]")
    ax_v.tick_params(labelbottom=False)
    ax_v.grid(True, alpha=0.3)
    ax_v.legend(loc="lower right", fontsize=8)

    ax_delta = fig.add_subplot(gs[2:4, 1], sharex=ax_v)
    steer_deg = np.rad2deg(states[:-1, 4])
    max_steer_deg = np.rad2deg(cfg.max_steer)
    ax_delta.plot(t, steer_deg, color="#2ca02c", lw=1.5, label="delta")
    ax_delta.axhline(max_steer_deg, color="red", ls=":", lw=1.0)
    ax_delta.axhline(-max_steer_deg, color="red", ls=":", lw=1.0)
    cursor_delta = ax_delta.axvline(0, color="red", lw=1.0)
    ax_delta.set_ylabel("Steer [deg]")
    ax_delta.tick_params(labelbottom=False)
    ax_delta.grid(True, alpha=0.3)

    ax_a = fig.add_subplot(gs[4:6, 1], sharex=ax_v)
    power_cap = np.minimum(cfg.max_accel, cfg.power_to_mass / (states[:-1, 3] + 0.1))
    ax_a.plot(t, a_long, color="#d62728", lw=1.5, label="a_long")
    ax_a.plot(t, power_cap, color="purple", ls="--", lw=1.0, label="power limit")
    ax_a.axhline(cfg.max_brake, color="red", ls=":", lw=1.0)
    cursor_a = ax_a.axvline(0, color="red", lw=1.0)
    ax_a.set_ylabel("Accel [m/s²]")
    ax_a.set_xlabel("Time [s]")
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=8)

    # Optional bottom-left: Live Kamm's Circle (G-G Diagram)
    gg_trail = None
    gg_dot = None
    if show_kamm_circle:
        ax_gg = fig.add_subplot(gs[3:5, 0])
        fric_circle = Circle((0, 0), a_fric, fill=False, ec="red", ls="--", lw=1.8, label=f"mu*g = {a_fric:.1f}")
        ax_gg.add_patch(fric_circle)
        ax_gg.plot(a_lat, a_long, color="lightgray", lw=0.8, alpha=0.7)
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

    def update(frame: int):
        x, y, psi, v, _ = states[frame]
        xr, yr = ref_proj[frame]
        fx, fy = frontier_xy[frame]

        car_patch.set_xy(car_polygon_points(x, y, psi))
        for cp, (cx, cy) in zip(circle_patches, get_car_circles(x, y, psi, cfg)):
            cp.center = (cx, cy)

        trail_line.set_data(states[: frame + 1, 0], states[: frame + 1, 1])
        horizon_line.set_data(preds[frame, 0, :], preds[frame, 1, :])
        los_line.set_data([x, fx], [y, fy])
        frontier_dot.set_data([fx], [fy])
        proj_dot.set_data([xr], [yr])
        proj_link.set_data([x, xr], [y, yr])

        t_now = t[frame]
        cursor_v.set_xdata([t_now, t_now])
        cursor_delta.set_xdata([t_now, t_now])
        cursor_a.set_xdata([t_now, t_now])

        artists = [
            car_patch, *circle_patches, trail_line, horizon_line, los_line, frontier_dot,
            proj_dot, proj_link, cursor_v, cursor_delta, cursor_a, hud_text,
        ]
        if show_kamm_circle:
            start_idx = max(0, frame - 25)
            gg_trail.set_data(a_lat[start_idx : frame + 1], a_long[start_idx : frame + 1])
            gg_dot.set_data([a_lat[frame]], [a_long[frame]])
            artists.extend([gg_trail, gg_dot])

        a_tot = np.hypot(a_long[frame], a_lat[frame])
        fs_label = FAILSAFE_LABELS[int(failsafe_mode[frame])]
        dist_str = (
            f"dist = {progress[frame]:5.1f} m (lap {progress[frame] / track_len:.2f})"
            if periodic
            else f"dist = {progress[frame]:4.1f}/{track_len:.1f} m"
        )
        hud_text.set_text(
            f"t = {t_now:4.1f} s | v = {v:4.2f} m/s | {dist_str} | LOS = {d_visible[frame]:4.1f}/{cfg.vis_range:.0f} m\n"
            f"|a| = {a_tot:4.2f}/{a_fric:.2f} | clr = {min_clearance[frame]:+5.2f} m | mode = {fs_label} | solve = {solve_ms[frame]:4.1f} ms"
        )
        return tuple(artists)

    anim = FuncAnimation(fig, update, frames=len(t), interval=int(cfg.dt * 1000), blit=False, repeat=True)
    plt.show()
    return anim


if __name__ == "__main__":
    print("Running Stage 4 Anti-ICS MPCC simulation...")
    results = run_simulation()
    cfg = results["cfg"]
    a_tot = np.hypot(results["controls"][:, 0], results["a_lat"])
    laps = results["progress"][-1] / results["track_length"]
    n_col = int(np.sum(results["collisions"]))
    print(
        f"Done ({cfg.track_type}). Dist: {results['progress'][-1]:.1f} m ({laps:.2f} laps) | "
        f"Min 3-circle clr: {np.min(results['min_clearance']):+.3f} m (col={n_col}) | "
        f"Peak |a|: {np.max(a_tot):.2f}/{cfg.mu * cfg.g:.2f} m/s^2 | "
        f"Mean solve: {np.mean(results['solve_times_ms']):.2f} ms"
    )
    animate_results(results)