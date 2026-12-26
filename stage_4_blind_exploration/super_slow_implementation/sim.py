"""
Stage 4 closed-loop simulation runner.
Currently uses a lightweight custom-map harness (Stage 3 rounded rectangle) to test
the zero-rebuild parameterized B-spline, per-knot SFC half-spaces, and Anti-ICS
braking envelope while world.py and planner.py are developed separately.
"""

import numpy as np

from config import Corridor, SimConfig, SplineSegment
from mpc import KinematicMPCC, build_rk4_integrator, eval_bspline_numpy


def generate_rectangle(cfg: SimConfig, n_points: int = 800) -> np.ndarray:
    """Counter-clockwise rounded rectangle centered at the origin, starting East (+x)."""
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


class CustomTrackHarness:
    """
    Temporary test harness standing in for world.py + planner.py.
    Slices a local M-control-point SplineSegment ahead of the car and builds
    per-knot local corridor half-spaces (A_k, b_k) around the track.
    """

    def __init__(self, cfg: SimConfig, waypoints_xy: np.ndarray):
        self.cfg = cfg
        closed = np.vstack([waypoints_xy, waypoints_xy[0]])
        seg_len = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
        self._s_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        self.length = float(self._s_cum[-1])
        self._pts = closed

        # Dense lookup table for fast projection and plotting
        n_lut = 2000
        self._s_lut = np.linspace(0.0, self.length, n_lut, endpoint=False)
        self._ds_lut = self.length / n_lut
        self._x_lut = np.interp(self._s_lut, self._s_cum, closed[:, 0])
        self._y_lut = np.interp(self._s_lut, self._s_cum, closed[:, 1])
        dx = np.gradient(self._x_lut, self._ds_lut, edge_order=2)
        dy = np.gradient(self._y_lut, self._ds_lut, edge_order=2)
        norm = np.hypot(dx, dy) + 1e-12
        self._tx_lut = dx / norm
        self._ty_lut = dy / norm

    def sample_xy(self, s: np.ndarray) -> np.ndarray:
        s_mod = np.mod(s, self.length)
        return np.vstack([
            np.interp(s_mod, self._s_cum, self._pts[:, 0]),
            np.interp(s_mod, self._s_cum, self._pts[:, 1]),
        ])

    def project(self, x: float, y: float, last_s: float | None = None, window_m: float = 12.0) -> float:
        n = len(self._s_lut)
        if last_s is None:
            cand = np.arange(n)
        else:
            center_idx = int(round((last_s % self.length) / self._ds_lut)) % n
            half_win = max(5, int(np.ceil(window_m / self._ds_lut)))
            cand = (center_idx + np.arange(-half_win, half_win + 1)) % n
        dx = x - self._x_lut[cand]
        dy = y - self._y_lut[cand]
        best = int(cand[int(np.argmin(dx * dx + dy * dy))])
        delta_s = (x - self._x_lut[best]) * self._tx_lut[best] + (y - self._y_lut[best]) * self._ty_lut[best]
        return float((self._s_lut[best] + delta_s) % self.length)

    def build_local_spline(self, s_anchor: float, theta_frontier: float | None = None) -> SplineSegment:
        """Extracts M uniformly spaced control points starting 1 interval behind s_anchor."""
        M = self.cfg.spline_num_ctrl
        ds = self.cfg.spline_ds
        # u = 0 corresponds to control point index 1 (center of [0, 1, 2])
        s_ctrl = s_anchor + (np.arange(M) - 1.0) * ds
        ctrl_pts = self.sample_xy(s_ctrl)
        seg_len = (M - 3) * ds
        frontier = seg_len if theta_frontier is None else min(theta_frontier, seg_len)
        return SplineSegment(ctrl_pts=ctrl_pts, ds=ds, length=seg_len, theta_frontier=frontier, gear=1)

    def build_corridor(self, spline: SplineSegment, theta_pred: np.ndarray) -> Corridor:
        """Builds per-knot 2-wall half-space corridor (left/right track walls) padded to K_max."""
        N = self.cfg.horizon
        K_max = self.cfg.sfc_max_faces
        w_eff = self.cfg.effective_corridor_half_width

        A = np.zeros((N, K_max, 2), dtype=float)
        b = np.full((N, K_max), 100.0, dtype=float)  # unused faces padded with 0*p <= 100

        for k in range(1, N + 1):
            th = float(np.clip(theta_pred[k], 0.0, spline.length))
            xr, yr, tx, ty, _ = eval_bspline_numpy(th, spline.ctrl_pts, spline.ds)
            nx, ny = -ty, tx  # left normal
            # Left wall:  n^T (p - p_r) <= w_eff  =>  n^T p <= n^T p_r + w_eff
            A[k - 1, 0, :] = [nx, ny]
            b[k - 1, 0] = nx * xr + ny * yr + w_eff
            # Right wall: -n^T (p - p_r) <= w_eff => -n^T p <= -n^T p_r + w_eff
            A[k - 1, 1, :] = [-nx, -ny]
            b[k - 1, 1] = -(nx * xr + ny * yr) + w_eff

        return Corridor(A=A, b=b)

    def sample_track(self, half_width: float, n_pts: int = 400) -> dict[str, np.ndarray]:
        idx = np.linspace(0, len(self._s_lut) - 1, n_pts, dtype=int)
        idx = np.append(idx, idx[0])
        xc, yc = self._x_lut[idx], self._y_lut[idx]
        nx, ny = -self._ty_lut[idx], self._tx_lut[idx]
        return {
            "center": np.column_stack([xc, yc]),
            "left": np.column_stack([xc + half_width * nx, yc + half_width * ny]),
            "right": np.column_stack([xc - half_width * nx, yc - half_width * ny]),
        }


def run_simulation(cfg: SimConfig | None = None) -> dict:
    if cfg is None:
        cfg = SimConfig()

    print(
        f"[Stage 4 MPC Test] Zero-rebuild B-spline (M={cfg.spline_num_ctrl}, ds={cfg.spline_ds} m) | "
        f"SFC K_max={cfg.sfc_max_faces} | Anti-ICS t_delay={cfg.t_delay} s"
    )

    track = CustomTrackHarness(cfg, generate_rectangle(cfg))
    mpc = KinematicMPCC(cfg)
    plant_rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

    # Initial 5-state plant: [px, py, psi, v, delta]
    s_global = 0.0
    spline = track.build_local_spline(s_global, theta_frontier=cfg.lidar_range)
    x0_ref, y0_ref, _, _, phi0_ref = eval_bspline_numpy(0.0, spline.ctrl_pts, spline.ds)
    state = np.array([x0_ref, y0_ref - 0.8, phi0_ref, 1.0, 0.0])

    a_prev = 0.0
    v_theta_prev = float(state[3])
    total_progress = 0.0
    last_theta_pred = np.linspace(0.0, cfg.horizon * cfg.dt * 2.0, cfg.horizon + 1)

    n_steps = int(cfg.sim_duration / cfg.dt)
    states = np.zeros((n_steps + 1, 5))
    controls = np.zeros((n_steps, 2))
    v_theta_log = np.zeros(n_steps)
    progress_log = np.zeros(n_steps)
    ref_proj_log = np.zeros((n_steps, 2))
    e_c_log = np.zeros(n_steps)
    e_l_log = np.zeros(n_steps)
    predictions = np.zeros((n_steps, 5, cfg.horizon + 1))
    a_lat_log = np.zeros(n_steps)
    solve_times = np.zeros(n_steps)
    statuses: list[str] = []

    states[0] = state

    for k in range(n_steps):
        prev_s = s_global
        s_global = track.project(state[0], state[1], last_s=prev_s)
        ds_step = s_global - prev_s
        if ds_step < -0.5 * track.length:
            ds_step += track.length
        elif ds_step > 0.5 * track.length:
            ds_step -= track.length
        total_progress += ds_step

        # Refresh local B-spline anchored at s_global (simulates sliding-window replanning)
        spline = track.build_local_spline(s_global, theta_frontier=cfg.lidar_range)
        corridor = track.build_corridor(spline, last_theta_pred)

        xr, yr, cos_phi, sin_phi, _ = eval_bspline_numpy(0.0, spline.ctrl_pts, spline.ds)
        ex, ey = state[0] - xr, state[1] - yr
        e_c_log[k] = sin_phi * ex - cos_phi * ey
        e_l_log[k] = -cos_phi * ex - sin_phi * ey
        ref_proj_log[k] = [xr, yr]
        progress_log[k] = total_progress
        a_lat_log[k] = (state[3] ** 2) * np.tan(state[4]) / cfg.wheelbase

        res = mpc.solve(state, 0.0, a_prev, v_theta_prev, spline, corridor)
        last_theta_pred = res.Theta_pred

        state = np.array(plant_rk4(state, res.u)).flatten()
        a_prev = float(res.u[0])
        v_theta_prev = res.v_theta

        states[k + 1] = state
        controls[k] = res.u
        v_theta_log[k] = res.v_theta
        predictions[k] = res.X_pred
        solve_times[k] = res.solve_ms
        statuses.append(res.status)

    return {
        "cfg": cfg,
        "time": np.arange(n_steps) * cfg.dt,
        "track": track.sample_track(cfg.corridor_half_width),
        "track_length": track.length,
        "states": states,
        "controls": controls,
        "v_theta": v_theta_log,
        "progress": progress_log,
        "ref_proj": ref_proj_log,
        "e_c": e_c_log,
        "e_l": e_l_log,
        "predictions": predictions,
        "a_lat": a_lat_log,
        "solve_times_ms": solve_times,
        "statuses": statuses,
    }


if __name__ == "__main__":
    results = run_simulation()
    cfg = results["cfg"]
    a_tot = np.hypot(results["controls"][:, 0], results["a_lat"])
    laps = results["progress"][-1] / results["track_length"]
    n_fallback = sum(1 for s in results["statuses"] if s != "ok")
    print(f"Stage 4 MPCC complete ({len(results['time'])} steps, {n_fallback} fallback steps).")
    print(f"Distance / Laps:  {results['progress'][-1]:.1f} m ({laps:.2f} laps)")
    print(
        f"Max |e_c|:        {np.max(np.abs(results['e_c'])):.3f} / "
        f"{cfg.effective_corridor_half_width:.2f} m (eff) | {cfg.corridor_half_width:.2f} m (wall)"
    )
    print(f"Max speed:        {np.max(results['states'][:, 3]):.2f} m/s")
    print(f"Peak |a_total|:   {np.max(a_tot):.2f} / {cfg.mu * cfg.g:.2f} m/s^2 (mu*g)")
    print(f"Mean solve time:  {np.mean(results['solve_times_ms']):.2f} ms")