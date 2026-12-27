"""
Stage 4 Closed-Loop Simulation Runner, Track Generators, Geometric LOS Frontier,
3-Circle Collision Verifier, Numerical Failsafe Ladder, and Live/Resumable Execution.
Depends on `config.py`, `mpc.py`, and `save_load.py`.
"""

from pathlib import Path
import threading
import traceback
import numpy as np

from config import SimConfig
from mpc import KinematicMPCC, ReferenceSpline, build_rk4_integrator
from save_load import LiveSimBuffer, load_checkpoint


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

    add_line(np.array([r90, 0.0]), np.array([42.0, 0.0]))
    add_arc(42.0, r180, r180, -np.pi / 2.0, np.pi / 2.0)
    add_line(np.array([42.0, 12.0]), np.array([22.0 + r90, 12.0]))
    add_arc(22.0 + r90, 12.0 + r90, r90, -np.pi / 2.0, -np.pi)
    add_line(np.array([22.0, 12.0 + r90]), np.array([22.0, 34.0 - r90]))
    add_arc(22.0 - r90, 34.0 - r90, r90, 0.0, np.pi / 2.0)
    add_line(np.array([22.0 - r90, 34.0]), np.array([r90, 34.0]))
    add_arc(r90, 34.0 - r90, r90, np.pi / 2.0, np.pi)
    add_line(np.array([0.0, 34.0 - r90]), np.array([0.0, r90]))
    add_arc(r90, r90, r90, np.pi, 1.5 * np.pi)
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

    dists_sq = (ref_xy[:, 0] - x) ** 2 + (ref_xy[:, 1] - y) ** 2
    idx0 = int(np.argmin(dists_sq))
    seg_len = np.hypot(np.diff(ref_xy[:, 0]), np.diff(ref_xy[:, 1]))
    s_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    lookahead = max(2.0, 0.5 * v)
    target_s = min(s_cum[-1], s_cum[idx0] + lookahead)
    target_idx = min(int(np.searchsorted(s_cum, target_s)), len(ref_xy) - 1)
    tx, ty = ref_xy[target_idx]

    c, s = np.cos(psi), np.sin(psi)
    dx_b = c * (tx - x) + s * (ty - y)
    dy_b = -s * (tx - x) + c * (ty - y)
    ld_sq = dx_b * dx_b + dy_b * dy_b + 1e-6
    delta_des = float(np.clip(np.arctan2(2.0 * cfg.wheelbase * dy_b, ld_sq), -cfg.max_steer, cfg.max_steer))
    delta_dot_cmd = float(np.clip((delta_des - delta) / cfg.dt, -cfg.max_steer_rate, cfg.max_steer_rate))

    a_lat = (v**2) * np.tan(delta) / cfg.wheelbase
    a_long_fric = float(np.sqrt(max(0.0, (cfg.mu * cfg.g) ** 2 - a_lat**2)))
    if v > 0.05:
        a_cmd = float(max(cfg.max_brake, -a_long_fric, -v / cfg.dt))
    else:
        a_cmd = 0.0
    return np.array([a_cmd, delta_dot_cmd])


# --- Setup, Stepping Loop, Synchronous & Live Simulation Runners ---

def prepare_simulation(
    cfg: SimConfig | None = None,
    resume_from: str | Path | None = None,
    target_duration: float | None = None,
) -> tuple[LiveSimBuffer, ReferenceSpline | None, dict]:
    """Initializes a fresh or resumed LiveSimBuffer (plus spline if further steps remain)."""
    if resume_from is not None:
        ckpt = load_checkpoint(resume_from)
        cfg = ckpt["cfg"]
        if target_duration is not None and target_duration > cfg.sim_duration:
            cfg.sim_duration = target_duration
        n_steps = max(int(round(cfg.sim_duration / cfg.dt)), ckpt["n_completed"])
        buf = LiveSimBuffer(
            cfg, n_steps, ckpt["track"], ckpt["track_length"], ckpt["periodic"],
            ckpt["logs"]["states"][0],
        )
        buf.load_prefix(ckpt["logs"], ckpt["n_completed"])
        resume_state = ckpt["resume_state"]
        spline = None
        if buf.n_completed < n_steps:
            waypoints, periodic = build_track(cfg)
            pad_fwd = cfg.horizon * cfg.dt * cfg.max_speed + 25.0
            spline = ReferenceSpline(waypoints, pad_fwd=pad_fwd, periodic=periodic)
        return buf, spline, resume_state

    if cfg is None:
        cfg = SimConfig()
    if target_duration is not None:
        cfg.sim_duration = target_duration

    waypoints, periodic = build_track(cfg)
    pad_fwd = cfg.horizon * cfg.dt * cfg.max_speed + 25.0
    spline = ReferenceSpline(waypoints, pad_fwd=pad_fwd, periodic=periodic)
    track = spline.sample_track(cfg.corridor_half_width)

    x0_ref, y0_ref, _, _, phi0_ref = spline.eval_point(0.0)
    init_state = np.array([x0_ref, y0_ref - 0.8, phi0_ref, 1.0, 0.0])
    n_steps = int(round(cfg.sim_duration / cfg.dt))
    buf = LiveSimBuffer(cfg, n_steps, track, spline.length, periodic, init_state)
    resume_state = {
        "a_prev": 0.0,
        "v_theta_prev": float(init_state[3]),
        "theta": spline.project(init_state[0], init_state[1]),
        "total_progress": 0.0,
        "fail_count": 0,
        "last_valid_U": None,
        "last_valid_X": None,
        "last_valid_V_theta": None,
        "mpc_warm_start": None,
    }
    return buf, spline, resume_state


def _run_loop(
    buf: LiveSimBuffer,
    spline: ReferenceSpline,
    resume_state: dict,
    save_path: str | Path | None = None,
    save_every: int = 10,
) -> None:
    cfg = buf.cfg
    start_k = buf.n_completed
    wall_P, wall_Q = build_wall_segments(buf.track)
    mpc = KinematicMPCC(cfg, spline)
    mpc.set_warm_start(resume_state.get("mpc_warm_start"))
    plant_rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

    state = buf.states[start_k].copy()
    a_prev = float(resume_state["a_prev"])
    v_theta_prev = float(resume_state["v_theta_prev"])
    theta = float(resume_state["theta"])
    total_progress = float(resume_state["total_progress"])
    fail_count = int(resume_state["fail_count"])
    last_valid_U = resume_state["last_valid_U"]
    last_valid_X = resume_state["last_valid_X"]
    last_valid_V_theta = resume_state["last_valid_V_theta"]

    def current_resume_state() -> dict:
        return {
            "a_prev": a_prev,
            "v_theta_prev": v_theta_prev,
            "theta": theta,
            "total_progress": total_progress,
            "fail_count": fail_count,
            "last_valid_U": last_valid_U,
            "last_valid_X": last_valid_X,
            "last_valid_V_theta": last_valid_V_theta,
            "mpc_warm_start": mpc.get_warm_start(),
        }

    try:
        for k in range(start_k, buf.n_steps):
            if buf.stop_event.is_set():
                break

            prev_theta = theta
            theta = spline.project(state[0], state[1], last_theta=prev_theta)
            d_theta = theta - prev_theta
            if buf.periodic:
                if d_theta < -0.5 * spline.length:
                    d_theta += spline.length
                elif d_theta > 0.5 * spline.length:
                    d_theta -= spline.length
            total_progress += d_theta

            xr, yr, cos_phi, sin_phi, _ = spline.eval_point(theta)
            ex, ey = state[0] - xr, state[1] - yr
            e_c = sin_phi * ex - cos_phi * ey
            e_l = -cos_phi * ex - sin_phi * ey
            a_lat = (state[3] ** 2) * np.tan(state[4]) / cfg.wheelbase

            theta_frontier, frontier_xy = compute_los_frontier(
                state[0], state[1], theta, spline, wall_P, wall_Q, cfg.vis_range
            )
            clr = compute_min_wall_clearance(state[0], state[1], state[2], wall_P, wall_Q, cfg)

            if k in cfg.force_fail_steps:
                sol = {"converged": False, "solve_ms": 0.0, "s_wall_max": 0.0, "s_ics": 0.0}
            else:
                sol = mpc.solve(state, theta, a_prev, v_theta_prev, theta_frontier)

            if sol["converged"]:
                fail_count = 0
                fs_mode = 0
                u_cmd = sol["u0"]
                v_theta_cmd = sol["v_theta0"]
                X_pred = sol["X_pred"]
                last_valid_U = sol["U_pred"]
                last_valid_X = sol["X_pred"]
                last_valid_V_theta = sol["V_theta_pred"]
            else:
                fail_count += 1
                if fail_count == 1 and last_valid_U is not None and last_valid_U.shape[1] >= 2:
                    fs_mode = 1
                    u_cmd = last_valid_U[:, 1]
                    v_theta_cmd = float(last_valid_V_theta[1])
                    X_pred = np.hstack([last_valid_X[:, 1:], last_valid_X[:, -1:]])
                else:
                    fs_mode = 2
                    ref_xy = last_valid_X[:2, :].T if last_valid_X is not None else buf.track["center"]
                    u_cmd = compute_ebrake_control(state, ref_xy, cfg)
                    v_theta_cmd = float(state[3])
                    X_pred = (
                        last_valid_X
                        if last_valid_X is not None
                        else np.repeat(state[:, None], cfg.horizon + 1, axis=1)
                    )

            next_state = np.array(plant_rk4(state, u_cmd)).flatten()
            a_prev = float(u_cmd[0])
            v_theta_prev = v_theta_cmd
            state = next_state

            buf.record_step(
                k,
                next_state,
                controls=u_cmd,
                v_theta=v_theta_cmd,
                theta=theta,
                progress=total_progress,
                ref_proj=np.array([xr, yr]),
                e_c=e_c,
                e_l=e_l,
                predictions=X_pred,
                a_lat=a_lat,
                solve_times_ms=sol["solve_ms"],
                theta_frontier=theta_frontier,
                frontier_xy=frontier_xy,
                d_visible=theta_frontier - theta,
                min_clearance=clr,
                collisions=clr < 0.0,
                s_wall_max=sol["s_wall_max"],
                s_ics=sol["s_ics"],
                failsafe_mode=fs_mode,
                converged=sol["converged"],
            )

            if save_path is not None and save_every > 0 and (k + 1) % save_every == 0:
                buf.save(save_path, current_resume_state())
    except Exception as exc:
        traceback.print_exc()
        with buf.lock:
            buf.error = exc
    finally:
        if save_path is not None and buf.n_completed > start_k:
            buf.save(save_path, current_resume_state())
        with buf.lock:
            buf.done = True


def start_live_simulation(
    cfg: SimConfig | None = None,
    *,
    save_path: str | Path | None = "sim_save.npz",
    resume_from: str | Path | None = None,
    target_duration: float | None = None,
    save_every: int = 10,
    generate: bool = True,
) -> tuple[LiveSimBuffer, threading.Thread | None]:
    """Starts (or resumes) simulation generation in a background thread and returns a LiveSimBuffer."""
    buf, spline, resume_state = prepare_simulation(
        cfg=cfg, resume_from=resume_from, target_duration=target_duration
    )
    print(
        f"[Note] Track='{buf.cfg.track_type}' | steps={buf.n_completed}/{buf.n_steps} | "
        f"R_vis={buf.cfg.vis_range:.1f} m | t_delay={buf.cfg.t_delay:.2f} s | save={save_path}"
    )

    if not generate or spline is None or buf.n_completed >= buf.n_steps:
        with buf.lock:
            buf.done = True
        return buf, None

    thread = threading.Thread(
        target=_run_loop,
        args=(buf, spline, resume_state, save_path, save_every),
        daemon=True,
    )
    thread.start()
    return buf, thread


def run_simulation(
    cfg: SimConfig | None = None,
    *,
    save_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    target_duration: float | None = None,
    save_every: int = 10,
) -> dict:
    """Runs (or resumes) a simulation synchronously and returns the standard results dict."""
    buf, spline, resume_state = prepare_simulation(
        cfg=cfg, resume_from=resume_from, target_duration=target_duration
    )
    print(
        f"[Note] Track='{buf.cfg.track_type}' | steps={buf.n_completed}/{buf.n_steps} | "
        f"R_vis={buf.cfg.vis_range:.1f} m | t_delay={buf.cfg.t_delay:.2f} s"
    )
    if spline is not None and buf.n_completed < buf.n_steps:
        _run_loop(buf, spline, resume_state, save_path=save_path, save_every=save_every)
    else:
        with buf.lock:
            buf.done = True
    return buf.to_dict()


if __name__ == "__main__":
    results = run_simulation(save_path="sim_save.npz")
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