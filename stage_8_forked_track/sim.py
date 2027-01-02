"""
Stage 8 Closed-Loop Simulation Runner:
- LiDAR + Conservative Wedge-Rasterized Log-Odds Occupancy Grid
- Local Algebraic Uniform Cubic B-Spline (Zero Solver Rebuilds)
- Strictly FREE-Only Convex Polygon Safe Flight Corridors (SFCs)
- Embedded Contingency Braking Tail with SFC-Native Coasting Step (`t_delay`)
- Virtual-Probe Active Blind-Corner Perception (`g_vis`)
- 3-Circle Collision Verifier (Walls + Circular Obstacles), Numerical Failsafe Ladder,
  Per-Component Compute Timing Profiler, and Live/Resumable Execution.
Depends on `config.py`, `mpc.py`, `world.py`, and `save_load.py`.
"""

import inspect
from pathlib import Path
import threading
import time
import traceback
import numpy as np

from config import CarConfig, DEFAULT_CAR_COLORS, SimConfig, VisualConfig, WorldConfig
from dataclasses import replace
from mpc import KinematicMPCC, ReferenceSpline, build_rk4_integrator
from save_load import LiveSimBuffer, SimEventLogger, default_event_log_path, load_checkpoint
from world import (
    LidarSensor,
    OccupancyGrid,
    assign_knots_to_sfcs,
    build_local_bspline,
    build_track,
    build_wall_segments,
    estimate_free_frontier_along_bspline,
    estimate_visibility_gradient,
    eval_uniform_cubic_bspline_2d,
    extract_oriented_rectangle_sfcs,
    extract_spline_indexed_polygon_sfcs,
)


# --- Track Spec Unpacking Helpers ---

def _unpack_track_spec(spec, cfg: SimConfig) -> dict:
    """Normalizes `world.build_track(cfg)` output (dict or tuple) into a standard dict."""
    if isinstance(spec, dict):
        waypoints = np.asarray(spec["waypoints"], dtype=np.float64)
        periodic = bool(spec.get("periodic", True))
        hw_left = spec.get("hw_left", None)
        hw_right = spec.get("hw_right", None)
        obstacles = spec.get("obstacles", None)
        start_s = spec.get("start_s", None)
        start_lat_offset = float(spec.get("start_lat_offset", -0.8))
        start_pose = spec.get("start_pose", None)
        branches = spec.get("branches", None)
        wall_polylines = spec.get("wall_polylines", None)
    else:
        waypoints = np.asarray(spec[0], dtype=np.float64)
        periodic = bool(spec[1])
        hw_left = spec[2] if len(spec) > 2 else None
        hw_right = spec[3] if len(spec) > 3 else None
        obstacles = spec[4] if len(spec) > 4 else None
        start_s = spec[5] if len(spec) > 5 else None
        start_lat_offset = -0.8
        start_pose = None
        branches = None
        wall_polylines = None

    if obstacles is None or len(obstacles) == 0:
        obs_arr = np.empty((0, 3), dtype=np.float64)
    else:
        obs_arr = np.asarray(obstacles, dtype=np.float64).reshape(-1, 3)

    return {
        "waypoints": waypoints,
        "periodic": periodic,
        "hw_left": None if hw_left is None else np.asarray(hw_left, dtype=np.float64),
        "hw_right": None if hw_right is None else np.asarray(hw_right, dtype=np.float64),
        "obstacles": obs_arr,
        "start_s": start_s,
        "start_lat_offset": start_lat_offset,
        "start_pose": None if start_pose is None else np.asarray(start_pose, dtype=np.float64),
        "branches": branches,
        "wall_polylines": wall_polylines,
    }


def _build_reference_spline(spec: dict, cfg: SimConfig) -> ReferenceSpline:
    """Constructs `ReferenceSpline` with optional asymmetric half-width profiles."""
    pad_fwd = cfg.spline_pad_fwd
    kwargs = {"pad_fwd": pad_fwd, "periodic": spec["periodic"]}
    sig = inspect.signature(ReferenceSpline.__init__)
    if "hw_left" in sig.parameters and spec["hw_left"] is not None:
        kwargs["hw_left"] = spec["hw_left"]
    if "hw_right" in sig.parameters and spec["hw_right"] is not None:
        kwargs["hw_right"] = spec["hw_right"]
    return ReferenceSpline(spec["waypoints"], **kwargs)


def _sample_track_from_spline(spline: ReferenceSpline, spec: dict, cfg: SimConfig) -> dict:
    """Samples centerline, left/right walls, and attaches obstacles and multi-branch wall data."""
    track = spline.sample_track(obstacles=spec["obstacles"])
    track["obstacles"] = spec["obstacles"]
    if spec.get("wall_polylines"):
        track["wall_polylines"] = [np.asarray(p, dtype=np.float64) for p in spec["wall_polylines"]]
    branches = spec.get("branches")
    if branches and len(branches) > 1:
        track["branch_centers"] = [np.asarray(b["waypoints"], dtype=np.float64) for b in branches[1:]]
    return track


def _make_lidar(cfg: SimConfig, wall_P: np.ndarray, wall_Q: np.ndarray, obstacles: np.ndarray | None) -> LidarSensor:
    return LidarSensor(cfg, wall_P, wall_Q, obstacles=obstacles)


# --- Geometry: 3-Circle Footprint & Collision Verification ---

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
    obstacles: np.ndarray | None = None,
) -> float:
    """
    Exact minimum Euclidean clearance [m] from the 3-circle vehicle footprint
    to all corridor wall segments and optional circular obstacles (ox, oy, radius).
    """
    centers = get_car_circles(x, y, psi, cfg)
    seg = wall_Q - wall_P
    seg_len_sq = np.sum(seg * seg, axis=1) + 1e-12

    min_clr = np.inf
    for cx, cy in centers:
        ap_x = cx - wall_P[:, 0]
        ap_y = cy - wall_P[:, 1]
        proj = np.clip((ap_x * seg[:, 0] + ap_y * seg[:, 1]) / seg_len_sq, 0.0, 1.0)
        dx = ap_x - proj * seg[:, 0]
        dy = ap_y - proj * seg[:, 1]
        d_wall = float(np.sqrt(np.min(dx * dx + dy * dy))) - cfg.circle_radius
        if d_wall < min_clr:
            min_clr = d_wall

        if obstacles is not None and len(obstacles) > 0:
            d_obs = np.hypot(cx - obstacles[:, 0], cy - obstacles[:, 1]) - obstacles[:, 2] - cfg.circle_radius
            min_obs = float(np.min(d_obs))
            if min_obs < min_clr:
                min_clr = min_obs

    return min_clr


# --- Numerical Failsafe Ladder (n+2+ Failsafe Braking & Distance-Tracked Steering) ---

def compute_failsafe_brake_control(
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
            spec = _unpack_track_spec(build_track(cfg), cfg)
            spline = _build_reference_spline(spec, cfg)
        return buf, spline, resume_state

    if cfg is None:
        cfg = SimConfig()
    if target_duration is not None:
        cfg.sim_duration = target_duration

    spec = _unpack_track_spec(build_track(cfg), cfg)
    spline = _build_reference_spline(spec, cfg)
    track = _sample_track_from_spline(spline, spec, cfg)

    if spec["start_pose"] is not None:
        sx, sy, spsi = spec["start_pose"][:3]
        init_state = np.array([sx, sy, spsi, 1.0, 0.0], dtype=np.float64)
    else:
        s0 = float(spec["start_s"]) if spec["start_s"] is not None else 0.0
        x0_ref, y0_ref, cos_p, sin_p, phi0_ref = spline.eval_point(s0)
        lat_off = spec["start_lat_offset"]
        nx0, ny0 = -sin_p, cos_p
        init_state = np.array(
            [x0_ref + lat_off * nx0, y0_ref + lat_off * ny0, phi0_ref, 1.0, 0.0],
            dtype=np.float64,
        )

    n_steps = int(round(cfg.sim_duration / cfg.dt))
    buf = LiveSimBuffer(cfg, n_steps, track, spline.length, spec["periodic"], init_state)

    occ_grid = OccupancyGrid.from_track(cfg, track)
    occ_grid.mark_footprint_free(init_state[0], init_state[1], init_state[2])

    resume_state = {
        "a_prev": 0.0,
        "v_theta_prev": float(init_state[3]),
        "theta": spline.project(init_state[0], init_state[1]),
        "total_progress": 0.0,
        "fail_count": 0,
        "last_valid_U": None,
        "last_valid_X": None,
        "last_valid_V_theta": None,
        "occ_log_odds": occ_grid.log_odds.copy(),
        "mpc_warm_start": None,
    }
    return buf, spline, resume_state


def _run_loop(
    buf: LiveSimBuffer,
    spline: ReferenceSpline,
    resume_state: dict,
    save_path: str | Path | None = None,
    save_every: int = 10,
    event_log_path: str | Path | None = None,
) -> None:
    cfg = buf.cfg
    start_k = buf.n_completed
    wall_P, wall_Q = build_wall_segments(buf.track)
    obstacles = buf.track.get("obstacles", None)
    lidar = _make_lidar(cfg, wall_P, wall_Q, obstacles)
    occ_grid = OccupancyGrid.from_track(cfg, buf.track)
    if resume_state.get("occ_log_odds") is not None:
        occ_grid.log_odds[:] = resume_state["occ_log_odds"]
    else:
        occ_grid.mark_footprint_free(buf.states[0, 0], buf.states[0, 1], buf.states[0, 2])

    # Zero-rebuild Stage 8 MPCC (strictly FREE-only SFCs + coasting-step contingency tail)
    mpc = KinematicMPCC(cfg)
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
    last_valid_X_b = None
    n_tail_steps = cfg.contingency_knots + 1  # 1 coasting step (t_delay) + N_b braking steps

    fs_names = ("NOMINAL", "SHIFTED", "FAILSAFE_BRAKE")
    prev_fs_mode = 0 if fail_count == 0 else (1 if fail_count == 1 else 2)
    fs_start_k: int | None = start_k if prev_fs_mode != 0 else None
    event_log: SimEventLogger | None = None
    if cfg.enable_event_log:
        resolved_log = (
            Path(event_log_path) if event_log_path is not None else default_event_log_path(save_path)
        )
        event_log = SimEventLogger(resolved_log, cfg, append=(start_k > 0))
    last_k = start_k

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
            "occ_log_odds": occ_grid.log_odds.copy(),
            "mpc_warm_start": mpc.get_warm_start(),
        }

    try:
        for k in range(start_k, buf.n_steps):
            if buf.stop_event.is_set():
                break

            t_tick_start = time.perf_counter()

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

            # 1. LiDAR scan
            t0_lidar = time.perf_counter()
            scan = lidar.scan(state[0], state[1], state[2], tick=k)
            lidar_ms = (time.perf_counter() - t0_lidar) * 1000.0

            # 2. Occupancy grid update (conservative wedge rasterization)
            t0_grid = time.perf_counter()
            occ_grid.update(scan["origin"], scan["endpoints"], scan["hits"])
            free_area, occ_area = occ_grid.mapped_areas()
            grid_ms = (time.perf_counter() - t0_grid) * 1000.0

            # 3. Local B-spline, strictly FREE-only SFCs, SFC-derived frontier & active perception g_vis
            t0_plan = time.perf_counter()
            local_sp = build_local_bspline(
                state[0], state[1], theta, spline, occ_grid, cfg
            )
            ctrl_pts = local_sp["ctrl_pts"]
            theta_loc0 = local_sp["theta_loc0"]

            if (
                last_valid_X is not None
                and last_valid_V_theta is not None
                and fail_count <= 1
                and last_valid_X.shape[1] >= cfg.horizon + 1
            ):
                # NOMINAL (fail_count=0): shift by 1 tick; SHIFTED (fail_count=1): shift by 2 ticks
                shift = 1 + fail_count
                tail_xy = np.repeat(last_valid_X[:2, -1:].T, shift, axis=0)
                seed_xy = np.vstack([last_valid_X[:2, shift + 1 :].T, tail_xy])
                vt_shifted = np.concatenate(
                    [last_valid_V_theta[shift:], np.full(shift, last_valid_V_theta[-1])]
                )
                s_seed = theta_loc0 + np.cumsum(vt_shifted * cfg.dt)
                _, dpos_s, _ = eval_uniform_cubic_bspline_2d(ctrl_pts, s_seed / cfg.bspline_ctrl_ds)
                seed_headings = np.arctan2(dpos_s[1], dpos_s[0])
                # Unstick SFC seeding: enforce minimum kinematic forward arc-length march into open FREE road
                s_floor = theta_loc0 + np.arange(1, cfg.horizon + 1, dtype=np.float64) * cfg.v_seed_min * cfg.dt
                stalled_mask = s_seed < s_floor
                if np.any(stalled_mask):
                    s_seed[stalled_mask] = s_floor[stalled_mask]
                    pos_f, dpos_f, _ = eval_uniform_cubic_bspline_2d(
                        ctrl_pts, s_seed[stalled_mask] / cfg.bspline_ctrl_ds
                    )
                    seed_xy[stalled_mask] = pos_f.T
                    seed_headings[stalled_mask] = np.arctan2(dpos_f[1], dpos_f[0])
            elif fail_count >= 2:
                # FAILSAFE_BRAKE: march seeds along the expected braking deceleration profile down to v = 0
                v_curr = max(float(state[3]), 0.0)
                a_dec = cfg.a_brake_safe
                s_seed = np.empty(cfg.horizon, dtype=np.float64)
                s_acc = theta_loc0
                for j in range(cfg.horizon):
                    v_next = max(0.0, v_curr - a_dec * cfg.dt)
                    s_acc += 0.5 * (v_curr + v_next) * cfg.dt
                    s_seed[j] = s_acc
                    v_curr = v_next
                pos_s, dpos_s, _ = eval_uniform_cubic_bspline_2d(ctrl_pts, s_seed / cfg.bspline_ctrl_ds)
                seed_xy = pos_s.T
                seed_headings = np.arctan2(dpos_s[1], dpos_s[0])
            else:
                # Initial tick (no prior plan yet)
                v_seed = max(float(state[3]), 2.0)
                s_seed = theta_loc0 + np.arange(1, cfg.horizon + 1) * v_seed * cfg.dt
                pos_s, dpos_s, _ = eval_uniform_cubic_bspline_2d(ctrl_pts, s_seed / cfg.bspline_ctrl_ds)
                seed_xy = pos_s.T
                seed_headings = np.arctan2(dpos_s[1], dpos_s[0])

            sfc_tail_corners = np.full((n_tail_steps, cfg.sfc_k_max, 2), np.nan, dtype=np.float64)
            sfc_b_Ax = None
            sfc_b_Ay = None
            sfc_b_b = None

            if cfg.use_contingency_tail:
                if (
                    last_valid_X_b is not None
                    and fail_count <= 1
                    and last_valid_X_b.shape == (5, n_tail_steps + 1)
                ):
                    tail_seed_xy = last_valid_X_b[:2, 1:].T
                    tail_seed_headings = last_valid_X_b[2, 1:]
                    seg_d = np.hypot(np.diff(last_valid_X_b[0, :]), np.diff(last_valid_X_b[1, :]))
                    s_tail = float(s_seed[-1]) + np.cumsum(seg_d)
                else:
                    v_curr = max(float(last_valid_X[3, -1]) if last_valid_X is not None else float(state[3]), 0.0)
                    a_dec = cfg.a_brake_safe
                    s_tail = np.empty(n_tail_steps, dtype=np.float64)
                    # Coasting step of duration t_delay at constant speed v_curr
                    s_acc = float(s_seed[-1]) + v_curr * cfg.t_delay
                    s_tail[0] = s_acc
                    for j in range(cfg.contingency_knots):
                        v_next = max(0.0, v_curr - a_dec * cfg.contingency_dt)
                        s_acc += 0.5 * (v_curr + v_next) * cfg.contingency_dt
                        s_tail[j + 1] = s_acc
                        v_curr = v_next
                    pos_t, dpos_t, _ = eval_uniform_cubic_bspline_2d(ctrl_pts, s_tail / cfg.bspline_ctrl_ds)
                    tail_seed_xy = pos_t.T
                    tail_seed_headings = np.arctan2(dpos_t[1], dpos_t[0])

            s_horizon_tail = max(
                float(np.max(s_seed)),
                float(np.max(s_tail)) if cfg.use_contingency_tail else 0.0,
            )
            s_end_loc = max(
                s_horizon_tail + cfg.sfc_station_ds,
                theta_loc0 + cfg.lidar_range + cfg.vis_probe_max_ahead,
            )
            s_scan_start = max(0.0, theta_loc0 - cfg.sfc_station_ds)

            if cfg.sfc_expansion_mode == "polygon_decomp":
                poly_seq = extract_spline_indexed_polygon_sfcs(
                    ctrl_pts,
                    s_scan_start,
                    s_end_loc,
                    occ_grid,
                    cfg,
                    fallback_pose=(float(state[0]), float(state[1]), float(state[2])),
                )
                sfc_Ax, sfc_Ay, sfc_b, sfc_corners = assign_knots_to_sfcs(
                    seed_xy, s_seed, poly_seq, cfg
                )
                if cfg.use_contingency_tail:
                    sfc_b_Ax, sfc_b_Ay, sfc_b_b, sfc_tail_corners = assign_knots_to_sfcs(
                        tail_seed_xy, s_tail, poly_seq, cfg
                    )
                last_poly = poly_seq[-1]
                theta_frontier_loc = float(last_poly["s_front"])
                theta_frontier = local_sp["s_start"] + theta_frontier_loc
                frontier_xy = last_poly["p_front"].copy()
                hit_frontier = bool(last_poly.get("hit_frontier", False))
            else:
                sfc_Ax, sfc_Ay, sfc_b, sfc_corners = extract_oriented_rectangle_sfcs(
                    seed_xy, seed_headings, occ_grid, cfg
                )
                if cfg.use_contingency_tail:
                    sfc_b_Ax, sfc_b_Ay, sfc_b_b, sfc_tail_corners = extract_oriented_rectangle_sfcs(
                        tail_seed_xy, tail_seed_headings, occ_grid, cfg
                    )
                theta_frontier_loc, frontier_xy, hit_frontier = estimate_free_frontier_along_bspline(
                    ctrl_pts, s_scan_start, s_end_loc, occ_grid, cfg
                )
                theta_frontier = local_sp["s_start"] + theta_frontier_loc

            if hit_frontier:
                probe_pose = None
                probe_theta = None
                if (
                    last_valid_X is not None
                    and last_valid_V_theta is not None
                    and fail_count == 0
                    and state[3] >= cfg.v_stall_thresh
                ):
                    k_p = min(max(0, int(cfg.vis_probe_lookahead_knot)), cfg.horizon)
                    probe_pose = (
                        float(last_valid_X[0, k_p]),
                        float(last_valid_X[1, k_p]),
                        float(last_valid_X[2, k_p]),
                    )
                    probe_theta = theta + float(np.sum(last_valid_V_theta[:k_p]) * cfg.dt)
                g_vis = estimate_visibility_gradient(
                    state[0], state[1], state[2], theta, theta_frontier, spline, occ_grid, cfg,
                    probe_pose=probe_pose,
                    probe_theta=probe_theta,
                )
            else:
                g_vis = np.zeros(2, dtype=np.float64)
            planner_ms = (time.perf_counter() - t0_plan) * 1000.0

            clr = compute_min_wall_clearance(
                state[0], state[1], state[2], wall_P, wall_Q, cfg, obstacles=obstacles
            )

            # 4. Zero-rebuild MPCC solve
            last_k = k
            if k in cfg.force_fail_steps:
                sol = {
                    "converged": False,
                    "solve_ms": 0.0,
                    "s_wall_max": 0.0,
                    "s_ics": 0.0,
                    "s_term_align": 0.0,
                    "return_status": "Forced_Failure",
                    "iter_count": 0,
                    "inf_pr": float("nan"),
                    "inf_du": float("nan"),
                }
            else:
                sol = mpc.solve(
                    state,
                    theta_loc0,
                    a_prev,
                    v_theta_prev,
                    ctrl_pts,
                    sfc_Ax,
                    sfc_Ay,
                    sfc_b,
                    g_vis,
                    sfc_b_Ax=sfc_b_Ax,
                    sfc_b_Ay=sfc_b_Ay,
                    sfc_b_b=sfc_b_b,
                )

                # Save-and-compare stall retry: preserve warm-start backup, try one cold start if stalled
                if sol["converged"]:
                    d_visible_now = max(0.0, theta_frontier - theta)
                    warm_prog = float(np.sum(sol["V_theta_pred"]) * cfg.dt)
                    if (
                        state[3] < cfg.v_stall_thresh
                        and warm_prog < cfg.sfc_station_ds
                        and d_visible_now > cfg.front_reach + cfg.sfc_station_ds
                    ):
                        saved_ws = mpc.get_warm_start()
                        mpc.set_warm_start(None)
                        cold_sol = mpc.solve(
                            state,
                            theta_loc0,
                            a_prev,
                            v_theta_prev,
                            ctrl_pts,
                            sfc_Ax,
                            sfc_Ay,
                            sfc_b,
                            g_vis,
                            sfc_b_Ax=sfc_b_Ax,
                            sfc_b_Ay=sfc_b_Ay,
                            sfc_b_b=sfc_b_b,
                        )
                        total_ms = sol["solve_ms"] + cold_sol["solve_ms"]
                        if (
                            cold_sol["converged"]
                            and float(np.sum(cold_sol["V_theta_pred"]) * cfg.dt) > warm_prog + 0.5 * cfg.sfc_station_ds
                            and cold_sol["s_wall_max"] <= sol["s_wall_max"] + 1e-2
                        ):
                            sol = dict(cold_sol)
                        else:
                            mpc.set_warm_start(saved_ws)
                        sol["solve_ms"] = total_ms

            if sol["converged"]:
                fail_count = 0
                fs_mode = 0
                u_cmd = sol["u0"]
                v_theta_cmd = sol["v_theta0"]
                X_pred = sol["X_pred"]
                last_valid_U = sol["U_pred"]
                last_valid_X = sol["X_pred"]
                last_valid_V_theta = sol["V_theta_pred"]
                last_valid_X_b = sol.get("X_b_pred")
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
                    u_cmd = compute_failsafe_brake_control(state, ref_xy, cfg)
                    v_theta_cmd = float(state[3])
                    X_pred = (
                        last_valid_X
                        if last_valid_X is not None
                        else np.repeat(state[:, None], cfg.horizon + 1, axis=1)
                    )

            if sol["converged"] and sol.get("X_b_pred") is not None:
                X_b_log = sol["X_b_pred"]
            elif last_valid_X_b is not None:
                X_b_log = last_valid_X_b
            else:
                X_b_log = np.full((5, n_tail_steps + 1), np.nan, dtype=np.float64)

            step_state = state
            next_state = np.array(plant_rk4(state, u_cmd)).flatten()
            a_prev = float(u_cmd[0])
            v_theta_prev = v_theta_cmd
            state = next_state

            tick_total_ms = (time.perf_counter() - t_tick_start) * 1000.0
            other_ms = max(0.0, tick_total_ms - sol["solve_ms"] - lidar_ms - grid_ms - planner_ms)
            d_vis_step = max(0.0, theta_frontier - theta)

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
                lidar_times_ms=lidar_ms,
                grid_times_ms=grid_ms,
                planner_times_ms=planner_ms,
                other_times_ms=other_ms,
                theta_frontier=theta_frontier,
                frontier_xy=frontier_xy,
                d_visible=d_vis_step,
                min_clearance=clr,
                collisions=clr < 0.0,
                s_wall_max=sol["s_wall_max"],
                s_ics=sol["s_ics"],
                s_term_align=sol.get("s_term_align", 0.0),
                failsafe_mode=fs_mode,
                converged=sol["converged"],
                lidar_origins=scan["origin"],
                lidar_angles=scan["angles"].astype(np.float32),
                lidar_ranges=scan["ranges"].astype(np.float32),
                lidar_hits=scan["hits"],
                mapped_free_area=free_area,
                mapped_occ_area=occ_area,
                g_vis=g_vis,
                bspline_ctrl=ctrl_pts.astype(np.float32),
                sfc_corners=sfc_corners.astype(np.float32),
                sfc_tail_corners=sfc_tail_corners.astype(np.float32),
                contingency_preds=X_b_log.astype(np.float32),
            )

            if event_log is not None:
                t_sim = k * cfg.dt
                lap = total_progress / spline.length
                d_vis = d_vis_step
                r_status = sol.get("return_status", "unknown")
                r_iter = sol.get("iter_count", -1)
                r_pr = sol.get("inf_pr", float("nan"))
                r_du = sol.get("inf_du", float("nan"))

                if clr < 0.0:
                    event_log.log_event(
                        "COLLISION", k, t_sim, step_state, lap,
                        f"clr={clr:+.3f}m s_wall={sol['s_wall_max']:.4f}m mode={fs_names[fs_mode]}",
                    )

                if not sol["converged"]:
                    event_log.log_event(
                        "SOLVER_FAIL", k, t_sim, step_state, lap,
                        f"fail_count={fail_count} mode={fs_names[fs_mode]} status={r_status} "
                        f"iter={r_iter} inf_pr={r_pr:.3e} inf_du={r_du:.3e} "
                        f"solve_ms={sol['solve_ms']:.1f} d_vis={d_vis:.1f}m clr={clr:+.3f}m",
                    )
                elif r_status not in ("Solve_Succeeded", "unknown"):
                    event_log.log_event(
                        "SOLVER_ACCEPTABLE", k, t_sim, step_state, lap,
                        f"status={r_status} iter={r_iter} inf_pr={r_pr:.3e} "
                        f"inf_du={r_du:.3e} solve_ms={sol['solve_ms']:.1f}",
                    )

                if fs_mode != prev_fs_mode:
                    if fs_mode == 0:
                        dur = k - fs_start_k if fs_start_k is not None else 0
                        detail = f"{fs_names[prev_fs_mode]} -> {fs_names[fs_mode]} ticks={dur}"
                        fs_start_k = None
                    else:
                        if fs_start_k is None:
                            fs_start_k = k
                        detail = f"{fs_names[prev_fs_mode]} -> {fs_names[fs_mode]}"
                    event_log.log_event("FAILSAFE_TRANSITION", k, t_sim, step_state, lap, detail)
                    prev_fs_mode = fs_mode

                if sol["converged"] and (
                    sol["s_wall_max"] > cfg.event_log_slack_thresh
                    or sol["s_ics"] > cfg.event_log_slack_thresh
                ):
                    event_log.log_event(
                        "EMERGENCY_BRAKE_ICS", k, t_sim, step_state, lap,
                        f"s_wall={sol['s_wall_max']:.4f}m s_ics={sol['s_ics']:.4f} "
                        f"s_term={sol.get('s_term_align', 0.0):.4f} clr={clr:+.3f}m d_vis={d_vis:.1f}m",
                    )

                if tick_total_ms >= cfg.event_log_slow_tick_ms:
                    event_log.log_event(
                        "SLOW_TICK", k, t_sim, step_state, lap,
                        f"tick_ms={tick_total_ms:.1f} mpc_ms={sol['solve_ms']:.1f} "
                        f"lidar_ms={lidar_ms:.1f} grid_ms={grid_ms:.1f} "
                        f"plan_ms={planner_ms:.1f} other_ms={other_ms:.1f} "
                        f"iter={r_iter} status={r_status}",
                    )

            if save_path is not None and save_every > 0 and (k + 1) % save_every == 0:
                buf.save(save_path, current_resume_state())
    except Exception as exc:
        traceback.print_exc()
        if event_log is not None:
            event_log.log_event(
                "SIM_EXCEPTION", last_k, last_k * cfg.dt, state,
                total_progress / spline.length if spline.length > 0.0 else 0.0,
                f"{type(exc).__name__}: {exc}",
            )
        with buf.lock:
            buf.error = exc
    finally:
        if event_log is not None:
            n_done = buf.n_completed
            if n_done > 0:
                min_clr_done = float(np.min(buf.min_clearance[:n_done]))
                mean_solve = float(np.mean(buf.solve_times_ms[:n_done]))
                max_solve = float(np.max(buf.solve_times_ms[:n_done]))
            else:
                min_clr_done = float("nan")
                mean_solve = 0.0
                max_solve = 0.0
            event_log.write_summary(
                n_done, total_progress, spline.length, min_clr_done, mean_solve, max_solve
            )
            event_log.close()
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
    event_log_path: str | Path | None = None,
) -> tuple[LiveSimBuffer, threading.Thread | None]:
    """Starts (or resumes) simulation generation in a background thread and returns a LiveSimBuffer."""
    buf, spline, resume_state = prepare_simulation(
        cfg=cfg, resume_from=resume_from, target_duration=target_duration
    )
    resolved_log_str = (
        str(Path(event_log_path) if event_log_path is not None else default_event_log_path(save_path))
        if buf.cfg.enable_event_log
        else "OFF"
    )
    print(
        f"[Note] Stage 8 | Car='{buf.cfg.car_name}' | Track='{buf.cfg.track_type}' (obs={buf.cfg.add_obstacles}) | "
        f"steps={buf.n_completed}/{buf.n_steps} | "
        f"LiDAR={buf.cfg.lidar_n_rays} rays/{buf.cfg.lidar_fov_deg:.0f} deg ({buf.cfg.lidar_range:.0f} m) | "
        f"B-spline M={buf.cfg.bspline_n_ctrl} | SFC K={buf.cfg.sfc_k_max} | "
        f"w_vis={buf.cfg.w_vis} | save={save_path} | event_log={resolved_log_str}"
    )

    if not generate or spline is None or buf.n_completed >= buf.n_steps:
        with buf.lock:
            buf.done = True
        return buf, None

    thread = threading.Thread(
        target=_run_loop,
        args=(buf, spline, resume_state, save_path, save_every, event_log_path),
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
    event_log_path: str | Path | None = None,
) -> dict:
    """Runs (or resumes) a simulation synchronously and returns the standard results dict."""
    buf, spline, resume_state = prepare_simulation(
        cfg=cfg, resume_from=resume_from, target_duration=target_duration
    )
    resolved_log_str = (
        str(Path(event_log_path) if event_log_path is not None else default_event_log_path(save_path))
        if buf.cfg.enable_event_log
        else "OFF"
    )
    print(
        f"[Note] Stage 8 | Car='{buf.cfg.car_name}' | Track='{buf.cfg.track_type}' (obs={buf.cfg.add_obstacles}) | "
        f"steps={buf.n_completed}/{buf.n_steps} | "
        f"LiDAR={buf.cfg.lidar_n_rays} rays/{buf.cfg.lidar_fov_deg:.0f} deg ({buf.cfg.lidar_range:.0f} m) | "
        f"B-spline M={buf.cfg.bspline_n_ctrl} | SFC K={buf.cfg.sfc_k_max} | w_vis={buf.cfg.w_vis} | "
        f"event_log={resolved_log_str}"
    )
    if spline is not None and buf.n_completed < buf.n_steps:
        _run_loop(
            buf, spline, resume_state,
            save_path=save_path, save_every=save_every, event_log_path=event_log_path,
        )
    else:
        with buf.lock:
            buf.done = True
    return buf.to_dict()


def _slugify_name(name: str, fallback: str) -> str:
    chars = [ch.lower() if ch.isalnum() else "_" for ch in name]
    slug = "".join(chars).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or fallback


def start_multi_live_simulation(
    world: WorldConfig,
    cars: list[CarConfig],
    *,
    visual: VisualConfig | None = None,
    save_prefix: str | Path | None = "sim_compare",
    save_every: int = 10,
    event_log_prefix: str | Path | None = None,
) -> tuple[list[LiveSimBuffer], list[threading.Thread]]:
    """Starts multiple independent car configs side-by-side in the same world definition."""
    if not cars:
        raise ValueError("cars list must be non-empty.")

    bufs: list[LiveSimBuffer] = []
    threads: list[threading.Thread] = []
    used_colors: set[str] = set()
    used_slugs: set[str] = set()

    for idx, car in enumerate(cars):
        color = car.car_color
        if color.lower() in used_colors:
            for cand in DEFAULT_CAR_COLORS:
                if cand.lower() not in used_colors:
                    color = cand
                    break
        used_colors.add(color.lower())
        car_eff = replace(car, car_color=color) if color != car.car_color else car

        base_slug = _slugify_name(car_eff.car_name, f"car_{idx + 1}")
        slug = base_slug
        if slug in used_slugs:
            slug = f"{base_slug}_{idx + 1}"
        used_slugs.add(slug)

        cfg = SimConfig.from_parts(world, car_eff, visual)
        car_save_path = Path(f"{save_prefix}_{slug}.npz") if save_prefix is not None else None
        if event_log_prefix is not None:
            car_log_path = Path(f"{event_log_prefix}_{slug}_events.log")
        elif car_save_path is None:
            car_log_path = Path(f"sim_events_{slug}.log")
        else:
            car_log_path = None

        buf, worker = start_live_simulation(
            cfg=cfg,
            save_path=car_save_path,
            save_every=save_every,
            event_log_path=car_log_path,
        )
        bufs.append(buf)
        if worker is not None:
            threads.append(worker)

    return bufs, threads


def run_multi_simulation(
    world: WorldConfig,
    cars: list[CarConfig],
    *,
    visual: VisualConfig | None = None,
    save_prefix: str | Path | None = None,
    save_every: int = 10,
    event_log_prefix: str | Path | None = None,
) -> list[dict]:
    """Runs multiple car configs synchronously in parallel threads and returns their results dicts."""
    bufs, threads = start_multi_live_simulation(
        world,
        cars,
        visual=visual,
        save_prefix=save_prefix,
        save_every=save_every,
        event_log_prefix=event_log_prefix,
    )
    for t in threads:
        t.join()
    return [b.to_dict() for b in bufs]


if __name__ == "__main__":
    results = run_simulation(save_path="sim_save.npz")
    cfg = results["cfg"]
    a_tot = np.hypot(results["controls"][:, 0], results["a_lat"])
    laps = results["progress"][-1] / results["track_length"]
    n_col = int(np.sum(results["collisions"]))
    n_fs = int(np.sum(results["failsafe_mode"] > 0))
    print(f"Stage 7 Zero-Rebuild MPCC complete ({len(results['time'])} steps, track='{cfg.track_type}').")
    print(f"Distance / Laps:    {results['progress'][-1]:.1f} m ({laps:.2f} laps)")
    print(f"Mapped free / occ:  {results['mapped_free_area'][-1]:.1f} m^2 / {results['mapped_occ_area'][-1]:.1f} m^2")
    print(f"Min 3-circle clr:   {np.min(results['min_clearance']):+.3f} m | Collisions: {n_col}")
    print(
        f"Max s_wall / s_ics / s_term: {np.max(results['s_wall_max']):.4f} m / "
        f"{np.max(results['s_ics']):.4f} m/s / {np.max(results['s_term_align']):.4f}"
    )
    print(f"Failsafe ticks:     {n_fs} (SHIFTED={int(np.sum(results['failsafe_mode']==1))}, FAILSAFE_BRAKE={int(np.sum(results['failsafe_mode']==2))})")
    print(f"Max / Final speed:  {np.max(results['states'][:, 3]):.2f} / {results['states'][-1, 3]:.2f} m/s")
    print(f"Peak |a_total|:     {np.max(a_tot):.2f} / {cfg.mu * cfg.g:.2f} m/s^2 (mu*g)")
    print(
        f"Mean compute [ms]:  MPC={np.mean(results['solve_times_ms']):.2f} | "
        f"LiDAR={np.mean(results['lidar_times_ms']):.2f} | "
        f"Grid={np.mean(results['grid_times_ms']):.2f} | "
        f"Plan/SFC={np.mean(results['planner_times_ms']):.2f} | "
        f"Other={np.mean(results['other_times_ms']):.2f}"
    )
