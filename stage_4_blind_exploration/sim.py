"""
Stage 3 Closed-Loop Simulation Runner & Track Waypoint Generators.
Depends on `config.py` and `mpc.py`.
"""

import numpy as np

from config import SimConfig
from mpc import KinematicMPCC, ReferenceSpline, build_rk4_integrator


def generate_figure8(cfg: SimConfig, n_points: int = 800) -> np.ndarray:
    """Generates closed-loop figure-8 (x, y) waypoints."""
    t = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    return np.column_stack([cfg.fig8_a * np.sin(t), cfg.fig8_b * np.sin(2.0 * t)])


def generate_rectangle(cfg: SimConfig, n_points: int = 800) -> np.ndarray:
    """
    Generates a counter-clockwise rounded rectangle centered at the origin,
    starting at the beginning of the bottom straight heading East (+x).
    """
    a, b = cfg.rect_a, cfg.rect_b
    r = min(cfg.rect_corner_radius, 0.45 * min(a, b))
    hx, hy = a / 2.0 - r, b / 2.0 - r

    n_seg = max(20, n_points // 8)
    pts = []

    def add_line(p0, p1):
        u = np.linspace(0.0, 1.0, n_seg, endpoint=False)
        pts.append(p0 + np.outer(u, p1 - p0))

    def add_arc(cx, cy, ang0, ang1):
        ang = np.linspace(ang0, ang1, n_seg, endpoint=False)
        pts.append(np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)]))

    add_line(np.array([-hx, -b / 2.0]), np.array([hx, -b / 2.0]))
    add_arc(hx, -hy, -np.pi / 2.0, 0.0)
    add_line(np.array([a / 2.0, -hy]), np.array([a / 2.0, hy]))
    add_arc(hx, hy, 0.0, np.pi / 2.0)
    add_line(np.array([hx, b / 2.0]), np.array([-hx, b / 2.0]))
    add_arc(-hx, hy, np.pi / 2.0, np.pi)
    add_line(np.array([-a / 2.0, hy]), np.array([-a / 2.0, -hy]))
    add_arc(-hx, -hy, np.pi, 1.5 * np.pi)

    return np.vstack(pts)


def run_simulation(cfg: SimConfig | None = None) -> dict:
    if cfg is None:
        cfg = SimConfig()

    print(
        f"[Note] Using placeholder wall-cushion noise/latency params "
        f"(wall_margin_base={cfg.wall_margin_base:.2f} m, wall_margin_tau={cfg.wall_margin_tau:.2f} s) - "
        f"update once sensor noise and actuation latency are measured in simulation."
    )

    waypoints = generate_rectangle(cfg)
    pad_fwd = cfg.horizon * cfg.dt * cfg.max_speed + 20.0
    spline = ReferenceSpline(waypoints, pad_fwd=pad_fwd)
    mpc = KinematicMPCC(cfg, spline)
    plant_rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

    # Initial 5-state plant: [px, py, psi, v, delta] (0.8 m lateral offset inside effective corridor)
    x0_ref, y0_ref, _, _, phi0_ref = spline.eval_point(0.0)
    state = np.array([x0_ref, y0_ref - 0.8, phi0_ref, 1.0, 0.0])
    a_prev = 0.0
    v_theta_prev = float(state[3])
    theta = spline.project(state[0], state[1])
    total_progress = 0.0

    n_steps = int(cfg.sim_duration / cfg.dt)
    states = np.zeros((n_steps + 1, 5))
    controls = np.zeros((n_steps, 2))            # [a, delta_dot]
    v_theta_log = np.zeros(n_steps)
    theta_log = np.zeros(n_steps)
    progress_log = np.zeros(n_steps)
    ref_proj_log = np.zeros((n_steps, 2))        # active (x_ref(theta0), y_ref(theta0))
    e_c_log = np.zeros(n_steps)
    e_l_log = np.zeros(n_steps)
    predictions = np.zeros((n_steps, 5, cfg.horizon + 1))
    a_lat_log = np.zeros(n_steps)
    solve_times = np.zeros(n_steps)

    states[0] = state

    for k in range(n_steps):
        prev_theta = theta
        theta = spline.project(state[0], state[1], last_theta=prev_theta)
        d_theta = theta - prev_theta
        if d_theta < -0.5 * spline.length:
            d_theta += spline.length
        elif d_theta > 0.5 * spline.length:
            d_theta -= spline.length
        total_progress += d_theta

        xr, yr, cos_phi, sin_phi, _ = spline.eval_point(theta)
        ex, ey = state[0] - xr, state[1] - yr
        e_c_log[k] = sin_phi * ex - cos_phi * ey
        e_l_log[k] = -cos_phi * ex - sin_phi * ey
        ref_proj_log[k] = [xr, yr]
        theta_log[k] = theta
        progress_log[k] = total_progress
        a_lat_log[k] = (state[3] ** 2) * np.tan(state[4]) / cfg.wheelbase

        u_opt, v_theta_opt, X_pred, solve_ms = mpc.solve(state, theta, a_prev, v_theta_prev)

        state = np.array(plant_rk4(state, u_opt)).flatten()
        a_prev = float(u_opt[0])
        v_theta_prev = v_theta_opt

        states[k + 1] = state
        controls[k] = u_opt
        v_theta_log[k] = v_theta_opt
        predictions[k] = X_pred
        solve_times[k] = solve_ms

    return {
        "cfg": cfg,
        "time": np.arange(n_steps) * cfg.dt,
        "track": spline.sample_track(cfg.corridor_half_width),
        "track_length": spline.length,
        "states": states,
        "controls": controls,
        "v_theta": v_theta_log,
        "theta": theta_log,
        "progress": progress_log,
        "ref_proj": ref_proj_log,
        "e_c": e_c_log,
        "e_l": e_l_log,
        "predictions": predictions,
        "a_lat": a_lat_log,
        "solve_times_ms": solve_times,
    }


if __name__ == "__main__":
    results = run_simulation()
    cfg = results["cfg"]
    a_tot = np.hypot(results["controls"][:, 0], results["a_lat"])
    laps = results["progress"][-1] / results["track_length"]
    print(f"Stage 3 MPCC complete ({len(results['time'])} steps).")
    print(f"Distance / Laps:  {results['progress'][-1]:.1f} m ({laps:.2f} laps)")
    print(
        f"Max |e_c|:        {np.max(np.abs(results['e_c'])):.3f} / "
        f"{cfg.effective_corridor_half_width:.2f} m (eff) | {cfg.corridor_half_width:.2f} m (wall)"
    )
    print(f"Max speed:        {np.max(results['states'][:, 3]):.2f} m/s")
    print(f"Peak |a_total|:   {np.max(a_tot):.2f} / {cfg.mu * cfg.g:.2f} m/s^2 (mu*g)")
    print(f"Mean solve time:  {np.mean(results['solve_times_ms']):.2f} ms")