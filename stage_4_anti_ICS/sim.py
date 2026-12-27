"""
Stage 4 Closed-Loop Simulation Runner, Track Generators, Geometric LOS Frontier,
3-Circle Collision Verifier, and Numerical Failsafe Ladder.
Depends on `config.py` and `mpc.py`.
"""

import numpy as np

from config import SimConfig
from mpc import KinematicMPCC, ReferenceSpline, build_rk4_integrator


# --- Track Waypoint Generators ---

def generate_figure8(cfg: SimConfig, n_points: int = 800) -> tuple[np.ndarray, bool]:
    """Generates closed-loop figure-8 (x, y) waypoints."""
    t = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    return np.column_stack([cfg.fig8_a * np.sin(t), cfg.fig8_b * np.sin(2.0 * t)]), True


def generate_rectangle(cfg: SimConfig, n_points: int = 800) -> tuple[np.ndarray, bool]:
    """Generates a counter-clockwise rounded rectangle starting on the bottom straight heading East."""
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
    return np.vstack(pts), True


def generate_blind_loop(n_points: int = 1000) -> tuple[np.ndarray, bool]:
    """
    Closed loop with tight 90-deg left/right blind corners and a 180-deg blind hairpin
    after a long straight, forcing Anti-ICS deceleration before Kamm's circle alone.
    """
    r90 = 4.5
    r180 = 6.0
    n_seg = max(25, n_points // 10)
    pts = []

    def add_line(p0, p1):
        u = np.linspace(0.0, 1.0, n_seg, endpoint=False)
        pts.append(p0 + np.outer(u, p1 - p0))

    def add_arc(cx, cy, radius, ang0, ang1):
        ang = np.linspace(ang0, ang1, n_seg, endpoint=False)
        pts.append(np.column_stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang)]))

    add_line(np.array([r90, 0.0]), np.array([42.0, 0.0]))                # 37.5 m East straight
    add_arc(42.0, r180, r180, -np.pi / 2.0, np.pi / 2.0)                 # 180-deg blind hairpin
    add_line(np.array([42.0, 12.0]), np.array([22.0 + r90, 12.0]))       # 15.5 m West straight
    add_arc(22.0 + r90, 12.0 + r90, r90, -np.pi / 2.0, -np.pi)           # 90-deg right blind corner
    add_line(np.array([22.0, 12.0 + r90]), np.array([22.0, 34.0 - r90])) # 13.0 m North straight
    add_arc(22.0 - r90, 34.0 - r90, r90, 0.0, np.pi / 2.0)               # 90-deg left blind corner
    add_line(np.array([22.0 - r90, 34.0]), np.array([r90, 34.0]))        # 13.0 m West straight
    add_arc(r90, 34.0 - r90, r90, np.pi / 2.0, np.pi)                    # 90-deg left blind corner
    add_line(np.array([0.0, 34.0 - r90]), np.array([0.0, r90]))          # 25.0 m South straight
    add_arc(r90, r90, r90, np.pi, 1.5 * np.pi)                           # 90-deg left blind corner
    return np.vstack(pts), True


def generate_dead_end(n_points: int = 500) -> tuple[np.ndarray, bool]:
    """Open non-periodic corridor with a 90-deg blind corner ending at a hard wall."""
    r = 5.0
    n_seg = max(30, n_points // 3)
    pts = []

    u = np.linspace(0.0, 1.0, n_seg, endpoint=False)
    pts.append(np.array([0.0, 0.0]) + np.outer(u, np.array([30.0, 0.0])))
    ang = np.linspace(-np.pi / 2.0, 0.0, n_seg, endpoint=False)
    pts.append(np.column_stack([30.0 + r * np.cos(ang), r + r * np.sin(ang)]))
    u_end = np.linspace(0.0, 1.0, n_seg, endpoint=True)
    pts.append(np.array([35.0, r]) + np.outer(u_end, np.array([0.0, 20.0])))
    return np.vstack(pts), False


def build_track(cfg: SimConfig) -> tuple[np.ndarray, bool]:
    if cfg.track_type == "blind_loop":
        return generate_blind_loop()
    if cfg.track_type == "dead_end":
        return generate_dead_end()
    if cfg.track_type == "rectangle":
        return generate_rectangle(cfg)
    if cfg.track_type == "figure8":
        return generate_figure8(cfg)
    raise ValueError(f"Unknown track_type: {cfg.track_type!r}")


# --- Geometry: Wall Segments, LOS Frontier, and 3-Circle Verification ---

def build_wall_segments(track: dict) -> tuple[np.ndarray, np.ndarray]:
    """Builds (P, Q) endpoint arrays for all corridor wall segments (including dead-end caps)."""
    left, right = track["left"], track["right"]
    p_list = [left[:-1], right[:-1]]
    q_list = [left[1:], right[1:]]
    if not track["periodic"]:
        p_list.append(np.array([left[0], left[-1]]))
        q_list.append(np.array([right[0], right[-1]]))
    return np.vstack(p_list), np.vstack(q_list)


def compute_los_frontier(
    x: float,
    y: float,
    theta: float,
    spline: ReferenceSpline,
    wall_P: np.ndarray,
    wall_Q: np.ndarray,
    vis_range: float,
    ds: float = 0.5,
) -> tuple[float, np.ndarray]:
    """
    Casts sightlines from (x, y) to future spline points up to vis_range and returns
    (unwrapped_theta_frontier, frontier_xy) at the furthest continuously unobstructed point.
    """
    max_s = vis_range if spline.periodic else min(vis_range, max(0.0, spline.length - theta))
    origin = np.array([x, y])
    wall_S = wall_Q - wall_P
    qp = wall_P - origin

    best_s = 0.0
    xr0, yr0, _, _, _ = spline.eval_point(theta)
    best_xy = np.array([xr0, yr0])

    s_samples = np.arange(ds, max_s + 1e-9, ds)
    if not spline.periodic and max_s > 0.0 and (len(s_samples) == 0 or s_samples[-1] < max_s - 1e-6):
        s_samples = np.append(s_samples, max_s)

    for s_off in s_samples:
        xr, yr, _, _, _ = spline.eval_point(theta + s_off)
        r = np.array([xr - x, yr - y])
        if np.hypot(r[0], r[1]) > vis_range:
            break

        # Vectorized segment-segment intersection test against all wall segments
        rxs = r[0] * wall_S[:, 1] - r[1] * wall_S[:, 0]
        valid = np.abs(rxs) > 1e-10
        if np.any(valid):
            rxs_v = rxs[valid]
            t = (qp[valid, 0] * wall_S[valid, 1] - qp[valid, 1] * wall_S[valid, 0]) / rxs_v
            u = (qp[valid, 0] * r[1] - qp[valid, 1] * r[0]) / rxs_v
            if np.any((t > 1e-6) & (t < 1.0 - 1e-6) & (u >= 0.0) & (u <= 1.0)):
                break

        best_s = float(s_off)
        best_xy = np.array([xr, yr])

    return theta + best_s, best_xy


def get_car_circles(x: float, y: float, psi: float, cfg: SimConfig) -> np.ndarray:
    """Returns (3, 2) world coordinates of the 3-circle vehicle footprint centers."""
    c, s = np.cos(psi), np.sin(psi)
    offsets = np.asarray(cfg.circle_offsets)
    return np.column_stack([x + offsets * c, y + offsets * s])


def compute_min_wall_clearance(
    x: float,
    y: float,
    psi: float,
    wall_P: np.ndarray,
    wall_Q: np.ndarray,
    cfg: SimConfig,
) -> float:
    """Exact minimum Euclidean clearance [m] from the 3-circle footprint to all wall segments."""
    centers = get_car_circles(x, y, psi, cfg)
    seg = wall_Q - wall_P
    seg_len_sq = np.sum(seg * seg, axis=1) + 1e-12

    min_dist = np.inf
    for cx, cy in centers:
        ap_x = cx - wall_P[:, 0]
        ap_y = cy - wall_P[:, 1]
        proj = np.clip((ap_x * seg[:, 0] + ap_y * seg[:, 1]) / seg_len_sq, 0.0, 1.0)
        dx = ap_x - proj * seg[:, 0]
        dy = ap_y - proj * seg[:, 1]
        d = float(np.sqrt(np.min(dx * dx + dy * dy)))
        if d < min_dist:
            min_dist = d
    return min_dist - cfg.circle_radius


# --- Numerical Failsafe Ladder (n+2+ Emergency Braking & Distance-Tracked Steering) ---

def compute_ebrake_control(
    state: np.ndarray,
    ref_xy: np.ndarray,
    cfg: SimConfig,
) -> np.ndarray:
    """
    Kamm-limited maximum safe braking with position/arc-length distance-tracked
    pure-pursuit steering along the last valid planned path.
    """
    x, y, psi, v, delta = state

    # Spatial arc-length projection onto last valid path
    dists_sq = (ref_xy[:, 0] - x) ** 2 + (ref_xy[:, 1] - y) ** 2
    idx0 = int(np.argmin(dists_sq))
    seg_len = np.hypot(np.diff(ref_xy[:, 0]), np.diff(ref_xy[:, 1]))
    s_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    lookahead = max(2.0, 0.5 * v)
    target_s = min(s_cum[-1], s_cum[idx0] + lookahead)
    target_idx = int(np.searchsorted(s_cum, target_s))
    target_idx = min(target_idx, len(ref_xy) - 1)
    tx, ty = ref_xy[target_idx]

    # Pure-pursuit steering in vehicle body frame
    c, s = np.cos(psi), np.sin(psi)
    dx_b = c * (tx - x) + s * (ty - y)
    dy_b = -s * (tx - x) + c * (ty - y)
    ld_sq = dx_b * dx_b + dy_b * dy_b + 1e-6
    delta_des = float(np.clip(np.arctan2(2.0 * cfg.wheelbase * dy_b, ld_sq), -cfg.max_steer, cfg.max_steer))
    delta_dot_cmd = float(np.clip((delta_des - delta) / cfg.dt, -cfg.max_steer_rate, cfg.max_steer_rate))

    # Kamm-limited maximum safe braking without reversing
    a_lat = (v**2) * np.tan(delta) / cfg.wheelbase
    a_long_fric = float(np.sqrt(max(0.0, (cfg.mu * cfg.g) ** 2 - a_lat**2)))
    if v > 0.05:
        a_cmd = float(max(cfg.max_brake, -a_long_fric, -v / cfg.dt))
    else:
        a_cmd = 0.0
    return np.array([a_cmd, delta_dot_cmd])


# --- Closed-Loop Simulation ---

def run_simulation(cfg: SimConfig | None = None) -> dict:
    if cfg is None:
        cfg = SimConfig()

    print(
        f"[Note] Track='{cfg.track_type}' | R_vis={cfg.vis_range:.1f} m | "
        f"t_delay={cfg.t_delay:.2f} s | w_wall_lin={cfg.w_wall_lin:.0f} | w_ics_lin={cfg.w_ics_lin:.0f}"
    )

    waypoints, periodic = build_track(cfg)
    pad_fwd = cfg.horizon * cfg.dt * cfg.max_speed + 25.0
    spline = ReferenceSpline(waypoints, pad_fwd=pad_fwd, periodic=periodic)
    track = spline.sample_track(cfg.corridor_half_width)
    wall_P, wall_Q = build_wall_segments(track)

    mpc = KinematicMPCC(cfg, spline)
    plant_rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

    # Initial 5-state plant: [px, py, psi, v, delta]
    x0_ref, y0_ref, _, _, phi0_ref = spline.eval_point(0.0)
    state = np.array([x0_ref, y0_ref - 0.8, phi0_ref, 1.0, 0.0])
    a_prev = 0.0
    v_theta_prev = float(state[3])
    theta = spline.project(state[0], state[1])
    total_progress = 0.0

    n_steps = int(cfg.sim_duration / cfg.dt)
    states = np.zeros((n_steps + 1, 5))
    controls = np.zeros((n_steps, 2))
    v_theta_log = np.zeros(n_steps)
    theta_log = np.zeros(n_steps)
    progress_log = np.zeros(n_steps)
    ref_proj_log = np.zeros((n_steps, 2))
    e_c_log = np.zeros(n_steps)
    e_l_log = np.zeros(n_steps)
    predictions = np.zeros((n_steps, 5, cfg.horizon + 1))
    a_lat_log = np.zeros(n_steps)
    solve_times = np.zeros(n_steps)

    # Stage 4 telemetry logs
    theta_frontier_log = np.zeros(n_steps)
    frontier_xy_log = np.zeros((n_steps, 2))
    d_visible_log = np.zeros(n_steps)
    min_clearance_log = np.zeros(n_steps)
    collisions_log = np.zeros(n_steps, dtype=bool)
    s_wall_log = np.zeros(n_steps)
    s_ics_log = np.zeros(n_steps)
    failsafe_log = np.zeros(n_steps, dtype=int)  # 0=NOMINAL, 1=SHIFTED, 2=EBRAKE
    converged_log = np.zeros(n_steps, dtype=bool)

    states[0] = state
    fail_count = 0
    last_valid_U: np.ndarray | None = None
    last_valid_X: np.ndarray | None = None
    last_valid_V_theta: np.ndarray | None = None

    for k in range(n_steps):
        prev_theta = theta
        theta = spline.project(state[0], state[1], last_theta=prev_theta)
        d_theta = theta - prev_theta
        if periodic:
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

        # Geometric LOS frontier & 3-circle wall clearance verification
        theta_frontier, frontier_xy = compute_los_frontier(
            state[0], state[1], theta, spline, wall_P, wall_Q, cfg.vis_range
        )
        theta_frontier_log[k] = theta_frontier
        frontier_xy_log[k] = frontier_xy
        d_visible_log[k] = theta_frontier - theta

        clr = compute_min_wall_clearance(state[0], state[1], state[2], wall_P, wall_Q, cfg)
        min_clearance_log[k] = clr
        collisions_log[k] = clr < 0.0

        # Always attempt nominal MPCC solve (unless forced failure test tick)
        if k in cfg.force_fail_steps:
            sol = {"converged": False, "solve_ms": 0.0, "s_wall_max": 0.0, "s_ics": 0.0}
        else:
            sol = mpc.solve(state, theta, a_prev, v_theta_prev, theta_frontier)

        solve_times[k] = sol["solve_ms"]
        s_wall_log[k] = sol["s_wall_max"]
        s_ics_log[k] = sol["s_ics"]
        converged_log[k] = sol["converged"]

        # Numerical Failsafe Ladder
        if sol["converged"]:
            fail_count = 0
            failsafe_log[k] = 0
            u_cmd = sol["u0"]
            v_theta_cmd = sol["v_theta0"]
            X_pred = sol["X_pred"]
            last_valid_U = sol["U_pred"]
            last_valid_X = sol["X_pred"]
            last_valid_V_theta = sol["V_theta_pred"]
        else:
            fail_count += 1
            if fail_count == 1 and last_valid_U is not None and last_valid_U.shape[1] >= 2:
                failsafe_log[k] = 1
                u_cmd = last_valid_U[:, 1]
                v_theta_cmd = float(last_valid_V_theta[1])
                X_pred = np.hstack([last_valid_X[:, 1:], last_valid_X[:, -1:]])
            else:
                failsafe_log[k] = 2
                ref_xy = last_valid_X[:2, :].T if last_valid_X is not None else track["center"]
                u_cmd = compute_ebrake_control(state, ref_xy, cfg)
                v_theta_cmd = float(state[3])
                X_pred = last_valid_X if last_valid_X is not None else np.repeat(state[:, None], cfg.horizon + 1, axis=1)

        state = np.array(plant_rk4(state, u_cmd)).flatten()
        a_prev = float(u_cmd[0])
        v_theta_prev = v_theta_cmd

        states[k + 1] = state
        controls[k] = u_cmd
        v_theta_log[k] = v_theta_cmd
        predictions[k] = X_pred

    return {
        "cfg": cfg,
        "time": np.arange(n_steps) * cfg.dt,
        "track": track,
        "track_length": spline.length,
        "periodic": periodic,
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
        "theta_frontier": theta_frontier_log,
        "frontier_xy": frontier_xy_log,
        "d_visible": d_visible_log,
        "min_clearance": min_clearance_log,
        "collisions": collisions_log,
        "s_wall_max": s_wall_log,
        "s_ics": s_ics_log,
        "failsafe_mode": failsafe_log,
        "converged": converged_log,
    }


if __name__ == "__main__":
    results = run_simulation()
    cfg = results["cfg"]
    a_tot = np.hypot(results["controls"][:, 0], results["a_lat"])
    laps = results["progress"][-1] / results["track_length"]
    n_col = int(np.sum(results["collisions"]))
    n_fs = int(np.sum(results["failsafe_mode"] > 0))
    print(f"Stage 4 MPCC complete ({len(results['time'])} steps, track='{cfg.track_type}').")
    print(f"Distance / Laps:    {results['progress'][-1]:.1f} m ({laps:.2f} laps)")
    print(f"Min 3-circle clr:   {np.min(results['min_clearance']):+.3f} m | Collisions: {n_col}")
    print(f"Max s_wall / s_ics: {np.max(results['s_wall_max']):.4f} m / {np.max(results['s_ics']):.4f} m")
    print(f"Failsafe ticks:     {n_fs} (SHIFTED={int(np.sum(results['failsafe_mode']==1))}, EBRAKE={int(np.sum(results['failsafe_mode']==2))})")
    print(f"Max / Final speed:  {np.max(results['states'][:, 3]):.2f} / {results['states'][-1, 3]:.2f} m/s")
    print(f"Peak |a_total|:     {np.max(a_tot):.2f} / {cfg.mu * cfg.g:.2f} m/s^2 (mu*g)")
    print(f"Mean solve time:    {np.mean(results['solve_times_ms']):.2f} ms")