"""
Stage 2 Visualization: 2D Track + Live MPC Horizon, Telemetry (with power-curve ceiling),
and Live Kamm's Circle (G-G Diagram). Depends on `sim_mpc.py`.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon
from matplotlib.gridspec import GridSpec

from sim_mpc import SimConfig, run_simulation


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


def animate_results(res: dict) -> None:
    cfg: SimConfig = res["cfg"]
    t = res["time"]
    ref = res["ref_path"]
    states = res["states"]
    controls = res["controls"]
    preds = res["predictions"]
    a_lat = res["a_lat"]
    a_long = controls[:, 0]
    solve_ms = res["solve_times_ms"]
    a_fric = cfg.mu * cfg.g

    fig = plt.figure(figsize=(14, 8), layout="constrained")
    fig.canvas.manager.set_window_title("Stage 2: Kinematic Bicycle NMPC + Friction Circle")
    gs = GridSpec(6, 2, width_ratios=[1.7, 1.0], figure=fig)

    # Top-left: 2D Track + Live Horizon
    ax_map = fig.add_subplot(gs[0:3, 0])
    ax_map.plot(ref[:, 0], ref[:, 1], "--", color="gray", lw=1.5, label="Reference")
    (trail_line,) = ax_map.plot([], [], "-", color="#1f77b4", lw=2.0, label="Driven")
    (horizon_line,) = ax_map.plot([], [], "-o", color="#ff7f0e", lw=2.0, ms=3, label="MPC horizon")

    car_patch = Polygon(car_polygon_points(*states[0, :3]), closed=True, fc="#2ca02c", ec="black", lw=1.2, zorder=5)
    ax_map.add_patch(car_patch)

    margin = 4.0
    ax_map.set_xlim(ref[:, 0].min() - margin, ref[:, 0].max() + margin)
    ax_map.set_ylim(ref[:, 1].min() - margin, ref[:, 1].max() + margin)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_anchor("N")
    ax_map.grid(True, alpha=0.3)
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")
    ax_map.legend(loc="upper right")
    hud_text = ax_map.text(0.02, 0.97, "", transform=ax_map.transAxes, va="top", family="monospace", fontsize=9)

    # Right column: Speed, Steering Angle, Acceleration + Power Curve
    ax_v = fig.add_subplot(gs[0:2, 1])
    ax_v.plot(t, states[:-1, 3], color="#1f77b4", lw=1.5, label="v")
    ax_v.axhline(cfg.ref_speed, color="gray", ls="--", lw=1.0, label="v_ref")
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

    # Bottom-left (right-aligned): Live Kamm's Circle (G-G Diagram)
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
        car_patch.set_xy(car_polygon_points(x, y, psi))
        trail_line.set_data(states[: frame + 1, 0], states[: frame + 1, 1])
        horizon_line.set_data(preds[frame, 0, :], preds[frame, 1, :])

        t_now = t[frame]
        cursor_v.set_xdata([t_now, t_now])
        cursor_delta.set_xdata([t_now, t_now])
        cursor_a.set_xdata([t_now, t_now])

        start_idx = max(0, frame - 25)
        gg_trail.set_data(a_lat[start_idx : frame + 1], a_long[start_idx : frame + 1])
        gg_dot.set_data([a_lat[frame]], [a_long[frame]])

        a_tot = np.hypot(a_long[frame], a_lat[frame])
        hud_text.set_text(
            f"t = {t_now:4.1f} s | v = {v:4.2f} m/s\n"
            f"|a| = {a_tot:4.2f}/{a_fric:.2f} m/s² | solve = {solve_ms[frame]:4.1f} ms"
        )
        return car_patch, trail_line, horizon_line, cursor_v, cursor_delta, cursor_a, gg_trail, gg_dot, hud_text

    anim = FuncAnimation(fig, update, frames=len(t), interval=int(cfg.dt * 1000), blit=False, repeat=True)
    plt.show()
    return anim


if __name__ == "__main__":
    print("Running Stage 2 NMPC simulation...")
    results = run_simulation()
    cfg = results["cfg"]
    a_tot = np.hypot(results["controls"][:, 0], results["a_lat"])
    print(
        f"Done. Mean CTE: {np.mean(results['cte']):.3f} m | "
        f"Peak |a|: {np.max(a_tot):.2f}/{cfg.mu * cfg.g:.2f} m/s^2 | "
        f"Mean solve: {np.mean(results['solve_times_ms']):.2f} ms"
    )
    animate_results(results)