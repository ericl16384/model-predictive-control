"""
Stage 8 Zero-Rebuild Unified Always-Feasible Cartesian MPCC Solver:
- Algebraic uniform cubic B-spline evaluated directly from `opti.parameter(2, M)` (acados-ready).
- Strictly FREE-only per-knot Safe Flight Corridor (SFC) linear half-spaces (`K_max` padded)
  with 3-circle footprint and per-face C2 normalized cubic cushion.
- Embedded coarse contingency braking tail branching from `(X[:, N], Theta[N])` with an
  SFC-native coasting/reaction step (`t_delay = max_failsafe_steps * dt`, `a = 0`, `delta_dot = 0`)
  followed by `N_b` braking knots (`a in [-a_brake_safe, 0]`, `a_fric_safe`, terminal stop `v_end <= S_b_stop`),
  all strictly inside FREE-only SFCs.
- Gentle direct active-perception visibility-gain reward (`-w_vis * compute_vis_shift`) on future
  knots (`k > vis_shift_k_safe`) without relaxing FREE-only SFC safety.
- Preserves `ReferenceSpline` and RK4 kinematic integrator.
Depends on `config.py` and `world.py`.
"""

import time
import casadi as ca
import numpy as np

from config import SimConfig
from world import eval_uniform_cubic_bspline_2d


def _extract_solver_stats(stats: dict | None, fallback_status: str = "unknown") -> dict:
    """Extracts IPOPT return status, iteration count, and final primal/dual residuals."""
    if not isinstance(stats, dict):
        return {
            "return_status": fallback_status,
            "iter_count": -1,
            "inf_pr": float("nan"),
            "inf_du": float("nan"),
        }
    iters = stats.get("iterations")
    inf_pr = float("nan")
    inf_du = float("nan")
    if isinstance(iters, dict):
        pr_seq = iters.get("inf_pr")
        du_seq = iters.get("inf_du")
        if pr_seq is not None and len(pr_seq) > 0:
            inf_pr = float(pr_seq[-1])
        if du_seq is not None and len(du_seq) > 0:
            inf_du = float(du_seq[-1])
    raw_status = stats.get("return_status")
    return {
        "return_status": str(raw_status) if raw_status else fallback_status,
        "iter_count": int(stats.get("iter_count", -1)),
        "inf_pr": inf_pr,
        "inf_du": inf_du,
    }


def build_rk4_integrator(wheelbase: float, dt: float, n_substeps: int = 1) -> ca.Function:
    """RK4 integrator for 5-state kinematic bicycle: x=[px, py, psi, v, delta], u=[a, delta_dot]."""
    x = ca.SX.sym("x", 5)
    u = ca.SX.sym("u", 2)

    def f(state, ctrl):
        psi, v, delta = state[2], state[3], state[4]
        a, delta_dot = ctrl[0], ctrl[1]
        return ca.vertcat(
            v * ca.cos(psi),
            v * ca.sin(psi),
            (v / wheelbase) * ca.tan(delta),
            a,
            delta_dot,
        )

    h = dt / float(n_substeps)
    x_next = x
    for _ in range(n_substeps):
        k1 = f(x_next, u)
        k2 = f(x_next + 0.5 * h * k1, u)
        k3 = f(x_next + 0.5 * h * k2, u)
        k4 = f(x_next + h * k3, u)
        x_next = x_next + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return ca.Function(f"rk4_step_{n_substeps}", [x, u], [x_next])


def build_bspline2d_fn(M: int) -> ca.Function:
    """
    Evaluates a 2D uniform cubic B-spline from `P_ctrl` (2, M) at scalar `u` via CasADi's
    native parametric `ca.bspline`, with C1 linear extrapolation outside [0, M - 3].
    Returns (x, y, dx_du, dy_du).
    """
    u_max = float(M - 3)
    knots = [np.arange(-3, M + 1, dtype=float).tolist()]

    P_ctrl = ca.MX.sym("P_ctrl", 2, M)
    u_s = ca.MX.sym("u_s", 1)
    p_s = ca.bspline(u_s, ca.vec(P_ctrl), knots, [3], 2)
    dp_s = ca.jacobian(p_s, u_s)
    raw_fn = ca.Function("bspline2d_raw", [P_ctrl, u_s], [p_s, dp_s])

    u = ca.MX.sym("u", 1)
    u_c = ca.fmin(ca.fmax(u, 0.0), u_max)
    pos_in, dpos_in = raw_fn(P_ctrl, u_c)

    p0 = (P_ctrl[:, 0] + 4.0 * P_ctrl[:, 1] + P_ctrl[:, 2]) / 6.0
    dp0 = 0.5 * (P_ctrl[:, 2] - P_ctrl[:, 0])
    p1 = (P_ctrl[:, M - 3] + 4.0 * P_ctrl[:, M - 2] + P_ctrl[:, M - 1]) / 6.0
    dp1 = 0.5 * (P_ctrl[:, M - 1] - P_ctrl[:, M - 3])

    px = ca.if_else(u < 0.0, p0[0] + u * dp0[0], ca.if_else(u > u_max, p1[0] + (u - u_max) * dp1[0], pos_in[0]))
    py = ca.if_else(u < 0.0, p0[1] + u * dp0[1], ca.if_else(u > u_max, p1[1] + (u - u_max) * dp1[1], pos_in[1]))
    dpx = ca.if_else(u < 0.0, dp0[0], ca.if_else(u > u_max, dp1[0], dpos_in[0]))
    dpy = ca.if_else(u < 0.0, dp0[1], ca.if_else(u > u_max, dp1[1], dpos_in[1]))

    return ca.Function("bspline2d_eval", [P_ctrl, u], [px, py, dpx, dpy])


class ReferenceSpline:
    """
    Arc-length-parameterized C2 cubic B-spline for ground-truth track walls, global projection,
    and Stage 7 local B-spline window generation (replaced by Stage 8 Dual D* Lite planner).
    Supports both periodic closed loops and non-periodic open/dead-end tracks.
    """

    def __init__(
        self,
        waypoints_xy: np.ndarray,
        hw_left: float | np.ndarray = 2.5,
        hw_right: float | np.ndarray = 2.5,
        n_knots: int = 240,
        pad_back: float = 10.0,
        pad_fwd: float = 60.0,
        n_lookup: int = 2400,
        periodic: bool = True,
    ):
        self.periodic = periodic

        hw_l_in = (
            np.full(len(waypoints_xy), float(hw_left), dtype=np.float64)
            if np.ndim(hw_left) == 0
            else np.asarray(hw_left, dtype=np.float64)
        )
        hw_r_in = (
            np.full(len(waypoints_xy), float(hw_right), dtype=np.float64)
            if np.ndim(hw_right) == 0
            else np.asarray(hw_right, dtype=np.float64)
        )

        if self.periodic:
            pts = np.vstack([waypoints_xy, waypoints_xy[0]])
            hw_l_pts = np.append(hw_l_in, hw_l_in[0])
            hw_r_pts = np.append(hw_r_in, hw_r_in[0])
        else:
            pts = waypoints_xy
            hw_l_pts = hw_l_in
            hw_r_pts = hw_r_in

        seg_len = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        s_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        self.length = float(s_cum[-1])

        if self.periodic:
            self.ds = self.length / n_knots
            s_u = np.linspace(0.0, self.length, n_knots, endpoint=False)
            x_u = np.interp(s_u, s_cum, pts[:, 0])
            y_u = np.interp(s_u, s_cum, pts[:, 1])
            hl_u = np.interp(s_u, s_cum, hw_l_pts)
            hr_u = np.interp(s_u, s_cum, hw_r_pts)

            n_back = int(np.ceil(pad_back / self.ds))
            n_fwd = int(np.ceil(pad_fwd / self.ds))
            idx = np.arange(-n_back, n_knots + n_fwd + 1)
            s_ext = idx * self.ds
            x_ext = x_u[idx % n_knots]
            y_ext = y_u[idx % n_knots]
            hl_ext = hl_u[idx % n_knots]
            hr_ext = hr_u[idx % n_knots]
        else:
            self.ds = self.length / (n_knots - 1)
            s_u = np.linspace(0.0, self.length, n_knots, endpoint=True)
            x_u = np.interp(s_u, s_cum, pts[:, 0])
            y_u = np.interp(s_u, s_cum, pts[:, 1])
            hl_u = np.interp(s_u, s_cum, hw_l_pts)
            hr_u = np.interp(s_u, s_cum, hw_r_pts)

            t0 = np.array([x_u[1] - x_u[0], y_u[1] - y_u[0]])
            t0 /= np.hypot(t0[0], t0[1]) + 1e-12
            t1 = np.array([x_u[-1] - x_u[-2], y_u[-1] - y_u[-2]])
            t1 /= np.hypot(t1[0], t1[1]) + 1e-12

            n_back = int(np.ceil(pad_back / self.ds))
            n_fwd = int(np.ceil(pad_fwd / self.ds))
            back_steps = np.arange(-n_back, 0) * self.ds
            fwd_steps = np.arange(1, n_fwd + 1) * self.ds

            s_ext = np.concatenate([back_steps, s_u, self.length + fwd_steps])
            x_ext = np.concatenate([x_u[0] + back_steps * t0[0], x_u, x_u[-1] + fwd_steps * t1[0]])
            y_ext = np.concatenate([y_u[0] + back_steps * t0[1], y_u, y_u[-1] + fwd_steps * t1[1]])
            hl_ext = np.concatenate([np.full(n_back, hl_u[0]), hl_u, np.full(n_fwd, hl_u[-1])])
            hr_ext = np.concatenate([np.full(n_back, hr_u[0]), hr_u, np.full(n_fwd, hr_u[-1])])

        self.x_fn = ca.interpolant("x_ref", "bspline", [s_ext], x_ext)
        self.y_fn = ca.interpolant("y_ref", "bspline", [s_ext], y_ext)
        self.hw_left_fn = ca.interpolant("hw_left_ref", "bspline", [s_ext], hl_ext)
        self.hw_right_fn = ca.interpolant("hw_right_ref", "bspline", [s_ext], hr_ext)

        s_sym = ca.MX.sym("s")
        self.dx_fn = ca.Function("dx_ref", [s_sym], [ca.jacobian(self.x_fn(s_sym), s_sym)])
        self.dy_fn = ca.Function("dy_ref", [s_sym], [ca.jacobian(self.y_fn(s_sym), s_sym)])

        self._s_lut = np.linspace(0.0, self.length, n_lookup, endpoint=not self.periodic)
        self._ds_lut = self.length / (n_lookup if self.periodic else (n_lookup - 1))
        self._x_lut = np.array([float(self.x_fn(s)) for s in self._s_lut])
        self._y_lut = np.array([float(self.y_fn(s)) for s in self._s_lut])
        self._hw_left_lut = np.array([float(self.hw_left_fn(s)) for s in self._s_lut])
        self._hw_right_lut = np.array([float(self.hw_right_fn(s)) for s in self._s_lut])
        dx_lut = np.array([float(self.dx_fn(s)) for s in self._s_lut])
        dy_lut = np.array([float(self.dy_fn(s)) for s in self._s_lut])
        norm = np.hypot(dx_lut, dy_lut) + 1e-12
        self._tx_lut = dx_lut / norm
        self._ty_lut = dy_lut / norm
        self._phi_lut = np.arctan2(dy_lut, dx_lut)

    def eval_point(self, theta: float) -> tuple[float, float, float, float, float]:
        """Returns (x_ref, y_ref, cos_phi, sin_phi, phi) at arc length theta."""
        if self.periodic:
            s = float(theta % self.length)
        else:
            s = float(np.clip(theta, 0.0, self.length))
        xr = float(self.x_fn(s))
        yr = float(self.y_fn(s))
        dx = float(self.dx_fn(s))
        dy = float(self.dy_fn(s))
        norm = float(np.hypot(dx, dy)) + 1e-12
        return xr, yr, dx / norm, dy / norm, float(np.arctan2(dy, dx))

    def project(self, x: float, y: float, last_theta: float | None = None, window_m: float = 12.0) -> float:
        """Projects (x, y) onto the spline in a local window around last_theta (or globally if None)."""
        n = len(self._s_lut)
        if last_theta is None:
            cand = np.arange(n)
        elif self.periodic:
            center_idx = int(round((last_theta % self.length) / self._ds_lut)) % n
            half_win = max(5, int(np.ceil(window_m / self._ds_lut)))
            cand = (center_idx + np.arange(-half_win, half_win + 1)) % n
        else:
            center_idx = int(np.clip(round(last_theta / self._ds_lut), 0, n - 1))
            half_win = max(5, int(np.ceil(window_m / self._ds_lut)))
            lo = max(0, center_idx - half_win)
            hi = min(n - 1, center_idx + half_win)
            cand = np.arange(lo, hi + 1)

        dx = x - self._x_lut[cand]
        dy = y - self._y_lut[cand]
        best_idx = int(cand[int(np.argmin(dx * dx + dy * dy))])

        ex = x - self._x_lut[best_idx]
        ey = y - self._y_lut[best_idx]
        delta_s = ex * self._tx_lut[best_idx] + ey * self._ty_lut[best_idx]
        s_proj = self._s_lut[best_idx] + delta_s
        if self.periodic:
            return float(s_proj % self.length)
        return float(np.clip(s_proj, 0.0, self.length))

    def sample_track(
        self,
        obstacles: np.ndarray | None = None,
        n_pts: int = 500,
    ) -> dict[str, np.ndarray | bool]:
        """Samples centerline and asymmetric left/right corridor walls for plotting and raycasting."""
        idx = np.linspace(0, len(self._s_lut) - 1, n_pts, dtype=int)
        if self.periodic:
            idx = np.append(idx, idx[0])
        xc, yc = self._x_lut[idx], self._y_lut[idx]
        nx, ny = -self._ty_lut[idx], self._tx_lut[idx]
        hl = self._hw_left_lut[idx]
        hr = self._hw_right_lut[idx]
        obs = (
            np.zeros((0, 3), dtype=np.float64)
            if obstacles is None or len(obstacles) == 0
            else np.asarray(obstacles, dtype=np.float64).reshape(-1, 3)
        )
        return {
            "center": np.column_stack([xc, yc]),
            "left": np.column_stack([xc + hl * nx, yc + hl * ny]),
            "right": np.column_stack([xc - hr * nx, yc - hr * ny]),
            "obstacles": obs,
            "periodic": self.periodic,
        }


class KinematicMPCC:
    """
    Stage 8 Zero-Rebuild Unified Always-Feasible Cartesian MPCC:
    - Hard dynamics, initial state, actuator/state box bounds, and motor power curve.
    - Algebraic uniform cubic B-spline parameterized by `P_ctrl` (2, M) — zero solver rebuilds.
    - Strictly FREE-only per-knot Safe Flight Corridors (`P_sfc_Ax`, `P_sfc_Ay`, `P_sfc_b`)
      applied to all 3 footprint circles with exact-penalty slack `S_wall[k]` + impact energy
      + per-face C2 cubic cushion.
    - Embedded coarse contingency braking tail branching from `(X[:, N], Theta[N])`:
      1 coasting/reaction step (`t_delay = max_failsafe_steps * dt`, `a = 0`, `delta_dot = 0`)
      followed by `N_b` braking knots (`a in [-a_brake_safe, 0]`, `a_fric_safe`, terminal stop
      `v_end <= S_b_stop`), all strictly inside FREE-only SFCs.
    - Gentle direct blind-corner active-perception reward (`-w_vis * compute_vis_shift`) on
      future knots (`k > vis_shift_k_safe`) without relaxing FREE-only SFC safety.
    - Softened terminal heading alignment bound (`e_psi_N`) with exact-penalty slack.
    - Soft Kamm's friction circle.
    """

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.N = cfg.horizon
        self.N_b = cfg.contingency_knots if cfg.use_contingency_tail else 0
        self.n_tail_steps = (self.N_b + 1) if self.N_b > 0 else 0  # 1 coasting step + N_b braking steps
        self.dt_b = cfg.contingency_dt
        self.M = cfg.bspline_n_ctrl
        self.K_max = cfg.sfc_k_max
        self.ds_ctrl = cfg.bspline_ctrl_ds

        self.rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)
        self.rk4_coast = (
            build_rk4_integrator(cfg.wheelbase, cfg.t_delay, n_substeps=1) if self.N_b > 0 else None
        )
        self.rk4_tail = (
            build_rk4_integrator(cfg.wheelbase, self.dt_b, n_substeps=2) if self.N_b > 0 else None
        )
        self.bspline2d_fn = build_bspline2d_fn(self.M)

        self.opti = ca.Opti()
        self.X = self.opti.variable(5, self.N + 1)
        self.Theta = self.opti.variable(self.N + 1)
        self.U = self.opti.variable(2, self.N)
        self.V_theta = self.opti.variable(self.N)
        self.S = self.opti.variable(self.N + 1)
        self.S_wall = self.opti.variable(self.N)
        self.S_term_epsi = self.opti.variable(1)

        # Runtime parameters (zero solver rebuilds across ticks/replanning)
        self.P_x0 = self.opti.parameter(5)
        self.P_theta0 = self.opti.parameter(1)
        self.P_a_prev = self.opti.parameter(1)
        self.P_v_theta_prev = self.opti.parameter(1)
        self.P_ctrl = self.opti.parameter(2, self.M)
        self.P_sfc_Ax = self.opti.parameter(self.K_max, self.N)
        self.P_sfc_Ay = self.opti.parameter(self.K_max, self.N)
        self.P_sfc_b = self.opti.parameter(self.K_max, self.N)
        self.P_g_vis = self.opti.parameter(2)

        if self.N_b > 0:
            # Index 0: branch from X[:, N]; index 1: post-coast (t_delay); indices 2..N_b+1: braking knots
            self.X_b = self.opti.variable(5, self.n_tail_steps + 1)
            self.Theta_b = self.opti.variable(self.n_tail_steps + 1)
            self.U_b = self.opti.variable(2, self.N_b)
            self.V_theta_b = self.opti.variable(self.n_tail_steps)
            self.S_b_fric = self.opti.variable(self.N_b + 1)
            self.S_b_wall = self.opti.variable(self.n_tail_steps)
            self.S_b_stop = self.opti.variable(1)

            self.P_sfc_b_Ax = self.opti.parameter(self.K_max, self.n_tail_steps)
            self.P_sfc_b_Ay = self.opti.parameter(self.K_max, self.n_tail_steps)
            self.P_sfc_b_b = self.opti.parameter(self.K_max, self.n_tail_steps)

        a_fric_sq = (cfg.mu * cfg.g) ** 2
        a_fric_safe_sq = cfg.a_fric_safe ** 2
        n_circles = len(cfg.circle_offsets)

        def contouring_terms(x_k, theta_k):
            xr, yr, dx, dy = self.bspline2d_fn(self.P_ctrl, theta_k / self.ds_ctrl)
            norm = ca.sqrt(dx**2 + dy**2 + 1e-12)
            cos_phi = dx / norm
            sin_phi = dy / norm

            ex = x_k[0] - xr
            ey = x_k[1] - yr
            # e_c > 0 is to the RIGHT of the spline; e_c < 0 is to the LEFT.
            e_c = sin_phi * ex - cos_phi * ey
            e_l = -cos_phi * ex - sin_phi * ey
            e_psi = 1.0 - (ca.cos(x_k[2]) * cos_phi + ca.sin(x_k[2]) * sin_phi)
            return e_c, e_l, e_psi

        def apply_sfc(x_k, s_w, Ax_param, Ay_param, b_param, knot_idx):
            """Applies strictly FREE-only SFC half-spaces to all 3 footprint circles with heading-aware R_min cushion."""
            cos_psi = ca.cos(x_k[2])
            sin_psi = ca.sin(x_k[2])
            d_margin = cfg.wall_margin_base + cfg.wall_margin_tau * x_k[3]
            R_min = cfg.min_turn_radius

            cushion = 0
            for d_j in cfg.circle_offsets:
                cx = x_k[0] + d_j * cos_psi
                cy = x_k[1] + d_j * sin_psi
                for face_i in range(self.K_max):
                    ax_i = Ax_param[face_i, knot_idx]
                    ay_i = Ay_param[face_i, knot_idx]
                    b_i = b_param[face_i, knot_idx]
                    lhs = ax_i * cx + ay_i * cy
                    self.opti.subject_to(lhs <= b_i + s_w)
                    d_clr = b_i - lhs
                    if cfg.wall_pin_turn_gain > 0.0:
                        dot_in = ax_i * cos_psi + ay_i * sin_psi
                        c_in = 0.5 * (dot_in + ca.sqrt(dot_in**2 + 1e-6))
                        c_in_sq = ca.fmin(c_in**2, 0.9999)
                        d_pin = cfg.wall_pin_turn_gain * R_min * (1.0 - ca.sqrt(1.0 - c_in_sq + 1e-6))
                        d_margin_i = d_margin + d_pin
                    else:
                        d_margin_i = d_margin
                    pen = ca.fmax(0.0, d_margin_i - d_clr) / d_margin_i
                    cushion += (cfg.w_wall / n_circles) * (pen**3)
            return cushion

        def sfc_terms_and_constraints(x_k, knot_idx):
            return apply_sfc(
                x_k, self.S_wall[knot_idx], self.P_sfc_Ax, self.P_sfc_Ay, self.P_sfc_b, knot_idx
            )

        def compute_vis_shift(x_k):
            dp_x = x_k[0] - self.P_x0[0]
            dp_y = x_k[1] - self.P_x0[1]
            raw_shift = cfg.vis_shift_gamma * (self.P_g_vis[0] * dp_x + self.P_g_vis[1] * dp_y)
            if cfg.vis_shift_max > 0.0:
                return cfg.vis_shift_max * ca.tanh(raw_shift / cfg.vis_shift_max)
            return 0.0

        cost = 0
        for k in range(self.N):
            e_c_k, e_l_k, e_psi_k = contouring_terms(self.X[:, k], self.Theta[k])

            a_k = self.U[0, k]
            delta_dot_k = self.U[1, k]
            v_theta_k = self.V_theta[k]
            a_prev = self.P_a_prev if k == 0 else self.U[0, k - 1]
            vt_prev = self.P_v_theta_prev if k == 0 else self.V_theta[k - 1]

            cost += (
                cfg.w_c * (e_c_k**2)
                + cfg.w_l * (e_l_k**2)
                + cfg.w_psi * e_psi_k
                - cfg.w_prog * v_theta_k
                + cfg.w_a * (a_k**2)
                + cfg.w_delta_dot * (delta_dot_k**2)
                + cfg.w_da * ((a_k - a_prev) ** 2)
                + cfg.w_dv_theta * ((v_theta_k - vt_prev) ** 2)
                + cfg.w_slack_lin * self.S[k]
                + cfg.w_slack_quad * (self.S[k] ** 2)
            )

            if k >= 1:
                knot_idx = k - 1
                s_w = self.S_wall[knot_idx]
                cushion_k = sfc_terms_and_constraints(self.X[:, k], knot_idx)
                cost += cushion_k + cfg.w_wall_lin * s_w + cfg.w_imp * s_w * (self.X[3, k] ** 2)
                if cfg.w_vis > 0.0 and k > cfg.vis_shift_k_safe:
                    cost -= cfg.w_vis * compute_vis_shift(self.X[:, k])

            a_lat_k = (self.X[3, k] ** 2) * ca.tan(self.X[4, k]) / cfg.wheelbase
            self.opti.subject_to(a_k**2 + a_lat_k**2 <= a_fric_sq + self.S[k])
            self.opti.subject_to(a_k * (self.X[3, k] + 0.1) <= cfg.power_to_mass)

        # Terminal knot k = N
        e_c_N, e_l_N, e_psi_N = contouring_terms(self.X[:, self.N], self.Theta[self.N])
        s_w_N = self.S_wall[self.N - 1]
        cushion_N = sfc_terms_and_constraints(self.X[:, self.N], self.N - 1)
        v_N = self.X[3, self.N]

        # Tightened terminal heading alignment bound (softened with exact-penalty slack)
        e_psi_lim = 1.0 - float(np.cos(cfg.e_psi_term_max))
        self.opti.subject_to(e_psi_N <= e_psi_lim + self.S_term_epsi)

        cost += (
            2.0 * (
                cfg.w_c * (e_c_N**2)
                + cfg.w_l * (e_l_N**2)
                + cfg.w_psi * e_psi_N
                + cushion_N
            )
            + cfg.w_wall_lin * s_w_N
            + cfg.w_imp * s_w_N * (v_N**2)
            + cfg.w_term_align_lin * self.S_term_epsi
            + cfg.w_slack_lin * self.S[self.N]
            + cfg.w_slack_quad * (self.S[self.N] ** 2)
        )
        if cfg.w_vis > 0.0 and self.N > cfg.vis_shift_k_safe:
            cost -= cfg.w_vis * compute_vis_shift(self.X[:, self.N])

        a_lat_N = (v_N**2) * ca.tan(self.X[4, self.N]) / cfg.wheelbase
        self.opti.subject_to(a_lat_N**2 <= a_fric_sq + self.S[self.N])

        # Embedded coarse contingency braking tail (Anti-ICS):
        # 1 coasting/reaction step (t_delay, a=0, delta_dot=0) + N_b braking knots inside FREE-only SFCs
        if self.N_b > 0:
            self.opti.subject_to(self.X_b[:, 0] == self.X[:, self.N])
            self.opti.subject_to(self.Theta_b[0] == self.Theta[self.N])

            # Step 0 -> 1: coasting/reaction step of duration t_delay (a = 0, delta_dot = 0)
            u_coast = ca.DM.zeros(2, 1)
            self.opti.subject_to(self.X_b[:, 1] == self.rk4_coast(self.X_b[:, 0], u_coast))
            self.opti.subject_to(self.Theta_b[1] == self.Theta_b[0] + self.V_theta_b[0] * cfg.t_delay)

            e_c_c, e_l_c, _ = contouring_terms(self.X_b[:, 1], self.Theta_b[1])
            s_bw_c = self.S_b_wall[0]
            apply_sfc(
                self.X_b[:, 1], s_bw_c,
                self.P_sfc_b_Ax, self.P_sfc_b_Ay, self.P_sfc_b_b, 0,
            )
            cost += (
                cfg.w_l * (e_l_c**2)
                + 0.05 * (e_c_c**2)
                + 0.05 * ((self.V_theta_b[0] - self.X_b[3, 0]) ** 2)
                + cfg.w_wall_lin * s_bw_c
                + cfg.w_imp * s_bw_c * (self.X_b[3, 1] ** 2)
            )

            # Steps 1..N_b (braking knots j = 0..N_b-1 transitioning j+1 -> j+2)
            for j in range(self.N_b):
                self.opti.subject_to(self.X_b[:, j + 2] == self.rk4_tail(self.X_b[:, j + 1], self.U_b[:, j]))
                self.opti.subject_to(
                    self.Theta_b[j + 2] == self.Theta_b[j + 1] + self.V_theta_b[j + 1] * self.dt_b
                )

                a_b = self.U_b[0, j]
                dd_b = self.U_b[1, j]
                a_lat_b = (self.X_b[3, j + 1] ** 2) * ca.tan(self.X_b[4, j + 1]) / cfg.wheelbase
                self.opti.subject_to(a_b**2 + a_lat_b**2 <= a_fric_safe_sq + self.S_b_fric[j])

                # Moderate regularization keeps tail Hessian well-conditioned under IPOPT objective scaling
                cost += (
                    0.1 * (a_b**2)
                    + 1.0 * (dd_b**2)
                    + 0.05 * (self.X_b[4, j + 1] ** 2)
                    + 0.05 * ((self.V_theta_b[j + 1] - self.X_b[3, j + 1]) ** 2)
                    + cfg.w_slack_lin * self.S_b_fric[j]
                    + cfg.w_slack_quad * (self.S_b_fric[j] ** 2)
                )

                # Strictly FREE-only SFC & contouring lag locking on braking knots (no progress reward)
                e_c_b, e_l_b, _ = contouring_terms(self.X_b[:, j + 2], self.Theta_b[j + 2])
                s_bw = self.S_b_wall[j + 1]
                apply_sfc(
                    self.X_b[:, j + 2], s_bw,
                    self.P_sfc_b_Ax, self.P_sfc_b_Ay, self.P_sfc_b_b, j + 1,
                )
                cost += (
                    cfg.w_l * (e_l_b**2)
                    + 0.05 * (e_c_b**2)
                    + cfg.w_wall_lin * s_bw
                    + cfg.w_imp * s_bw * (self.X_b[3, j + 2] ** 2)
                )

            end_idx = self.n_tail_steps
            a_lat_b_end = (self.X_b[3, end_idx] ** 2) * ca.tan(self.X_b[4, end_idx]) / cfg.wheelbase
            self.opti.subject_to(a_lat_b_end**2 <= a_fric_safe_sq + self.S_b_fric[self.N_b])
            cost += (
                0.05 * (self.X_b[4, end_idx] ** 2)
                + cfg.w_slack_lin * self.S_b_fric[self.N_b]
                + cfg.w_slack_quad * (self.S_b_fric[self.N_b] ** 2)
            )

            # Terminal stop constraint (v_end <= S_b_stop) with horizon-scaled exact-penalty slack
            self.opti.subject_to(self.X_b[3, end_idx] <= self.S_b_stop)
            cost += cfg.w_ics_lin * self.S_b_stop

        self._cost_expr = cost
        self.opti.minimize(cost)

        # Hard dynamics & initial conditions
        self.opti.subject_to(self.X[:, 0] == self.P_x0)
        self.opti.subject_to(self.Theta[0] == self.P_theta0)
        for k in range(self.N):
            self.opti.subject_to(self.X[:, k + 1] == self.rk4(self.X[:, k], self.U[:, k]))
            self.opti.subject_to(self.Theta[k + 1] == self.Theta[k] + self.V_theta[k] * cfg.dt)

        # Hard state/actuator bounds & non-negative slacks
        self.opti.subject_to(self.opti.bounded(cfg.min_speed, self.X[3, :], cfg.max_speed))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer, self.X[4, :], cfg.max_steer))
        self.opti.subject_to(self.opti.bounded(cfg.max_brake, self.U[0, :], cfg.max_accel))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer_rate, self.U[1, :], cfg.max_steer_rate))
        self.opti.subject_to(self.opti.bounded(0.0, self.V_theta, cfg.max_speed))
        self.opti.subject_to(self.S >= 0.0)
        self.opti.subject_to(self.S_wall >= 0.0)
        self.opti.subject_to(self.S_term_epsi >= 0.0)

        if self.N_b > 0:
            self.opti.subject_to(self.opti.bounded(cfg.min_speed, self.X_b[3, :], cfg.max_speed))
            self.opti.subject_to(self.opti.bounded(-cfg.max_steer, self.X_b[4, :], cfg.max_steer))
            self.opti.subject_to(self.opti.bounded(-cfg.a_brake_safe, self.U_b[0, :], 0.0))
            self.opti.subject_to(self.opti.bounded(-cfg.max_steer_rate, self.U_b[1, :], cfg.max_steer_rate))
            self.opti.subject_to(self.opti.bounded(0.0, self.V_theta_b, cfg.max_speed))
            self.opti.subject_to(self.S_b_fric >= 0.0)
            self.opti.subject_to(self.S_b_wall >= 0.0)
            self.opti.subject_to(self.S_b_stop >= 0.0)

        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": 150,
            "ipopt.tol": 1e-4,
            "ipopt.acceptable_tol": 1e-4,
            "ipopt.acceptable_iter": 5,
        }
        self.opti.solver("ipopt", opts)

        self._prev_X: np.ndarray | None = None
        self._prev_U: np.ndarray | None = None
        self._prev_Theta: np.ndarray | None = None
        self._prev_V_theta: np.ndarray | None = None
        self._prev_X_b: np.ndarray | None = None
        self._prev_U_b: np.ndarray | None = None
        self._prev_V_theta_b: np.ndarray | None = None

    def get_warm_start(self) -> dict[str, np.ndarray | None]:
        return {
            "X": self._prev_X,
            "U": self._prev_U,
            "Theta": self._prev_Theta,
            "V_theta": self._prev_V_theta,
            "X_b": self._prev_X_b,
            "U_b": self._prev_U_b,
            "V_theta_b": self._prev_V_theta_b,
        }

    def set_warm_start(self, ws: dict[str, np.ndarray | None] | None) -> None:
        if not ws:
            return
        self._prev_X = ws.get("X")
        self._prev_U = ws.get("U")
        self._prev_Theta = ws.get("Theta")
        self._prev_V_theta = ws.get("V_theta")
        self._prev_X_b = ws.get("X_b")
        self._prev_U_b = ws.get("U_b")
        self._prev_V_theta_b = ws.get("V_theta_b")

    def solve(
        self,
        x0: np.ndarray,
        theta_loc0: float,
        a_prev: float,
        v_theta_prev: float,
        ctrl_pts: np.ndarray,
        sfc_Ax: np.ndarray,
        sfc_Ay: np.ndarray,
        sfc_b: np.ndarray,
        g_vis: np.ndarray,
        sfc_b_Ax: np.ndarray | None = None,
        sfc_b_Ay: np.ndarray | None = None,
        sfc_b_b: np.ndarray | None = None,
    ) -> dict:
        self.opti.set_value(self.P_x0, x0)
        self.opti.set_value(self.P_theta0, theta_loc0)
        self.opti.set_value(self.P_a_prev, a_prev)
        self.opti.set_value(self.P_v_theta_prev, v_theta_prev)
        self.opti.set_value(self.P_ctrl, ctrl_pts)
        self.opti.set_value(self.P_sfc_Ax, sfc_Ax)
        self.opti.set_value(self.P_sfc_Ay, sfc_Ay)
        self.opti.set_value(self.P_sfc_b, sfc_b)
        self.opti.set_value(self.P_g_vis, g_vis)

        if self.N_b > 0:
            if sfc_b_Ax is None or sfc_b_Ay is None or sfc_b_b is None:
                self.opti.set_value(self.P_sfc_b_Ax, np.zeros((self.K_max, self.n_tail_steps)))
                self.opti.set_value(self.P_sfc_b_Ay, np.zeros((self.K_max, self.n_tail_steps)))
                self.opti.set_value(self.P_sfc_b_b, np.full((self.K_max, self.n_tail_steps), 100.0))
            else:
                self.opti.set_value(self.P_sfc_b_Ax, sfc_b_Ax)
                self.opti.set_value(self.P_sfc_b_Ay, sfc_b_Ay)
                self.opti.set_value(self.P_sfc_b_b, sfc_b_b)

        if self._prev_X is not None and self._prev_V_theta is not None:
            X_guess = np.hstack([self._prev_X[:, 1:], self._prev_X[:, -1:]])
            X_guess[:, 0] = x0
            U_guess = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
            vt_guess = np.append(self._prev_V_theta[1:], self._prev_V_theta[-1])
            # Reconstruct local theta guess cleanly in the new local B-spline frame
            theta_guess = np.concatenate(([theta_loc0], theta_loc0 + np.cumsum(vt_guess * self.cfg.dt)))

            self.opti.set_initial(self.X, X_guess)
            self.opti.set_initial(self.U, U_guess)
            self.opti.set_initial(self.Theta, theta_guess)
            self.opti.set_initial(self.V_theta, vt_guess)
        else:
            v_init = max(float(x0[3]), 2.0)
            theta_guess = theta_loc0 + np.arange(self.N + 1) * v_init * self.cfg.dt
            pos_init, dpos_init, _ = eval_uniform_cubic_bspline_2d(ctrl_pts, theta_guess / self.ds_ctrl)
            X_guess = np.zeros((5, self.N + 1))
            phi_prev = float(x0[2])
            for k in range(self.N + 1):
                phi = float(np.arctan2(dpos_init[1, k], dpos_init[0, k]))
                phi = phi_prev + float(np.arctan2(np.sin(phi - phi_prev), np.cos(phi - phi_prev)))
                phi_prev = phi
                X_guess[:, k] = [pos_init[0, k], pos_init[1, k], phi, v_init, 0.0]
            X_guess[:, 0] = x0

            self.opti.set_initial(self.X, X_guess)
            self.opti.set_initial(self.U, np.zeros((2, self.N)))
            self.opti.set_initial(self.Theta, theta_guess)
            self.opti.set_initial(self.V_theta, np.full(self.N, v_init))

        if self.N_b > 0:
            dt_b_steps = np.concatenate(([self.cfg.t_delay], np.full(self.N_b, self.dt_b)))
            if (
                self._prev_X_b is not None
                and self._prev_U_b is not None
                and self._prev_V_theta_b is not None
                and self._prev_X_b.shape == (5, self.n_tail_steps + 1)
                and self._prev_U_b.shape == (2, self.N_b)
                and self._prev_V_theta_b.shape == (self.n_tail_steps,)
                and abs(float(X_guess[3, self.N]) - float(self._prev_X_b[3, 0])) <= 2.0
            ):
                Xb_guess = self._prev_X_b.copy()
                Xb_guess[:, 0] = X_guess[:, self.N]
                Xb_guess[:, 1] = np.array(self.rk4_coast(Xb_guess[:, 0], [0.0, 0.0])).flatten()
                Ub_guess = self._prev_U_b.copy()
                vt_b_guess = self._prev_V_theta_b.copy()
                theta_b_guess = np.concatenate(
                    ([theta_guess[-1]], theta_guess[-1] + np.cumsum(vt_b_guess * dt_b_steps))
                )
            else:
                v_curr = max(float(X_guess[3, self.N]), 0.0)
                a_dec = self.cfg.a_brake_safe
                a_init = -min(a_dec, v_curr / (self.N_b * self.dt_b))
                theta_b_guess = np.empty(self.n_tail_steps + 1, dtype=np.float64)
                theta_b_guess[0] = theta_guess[-1]
                v_b = np.empty(self.n_tail_steps + 1, dtype=np.float64)
                v_b[0] = v_curr
                Ub_guess = np.zeros((2, self.N_b), dtype=np.float64)
                vt_b_guess = np.zeros(self.n_tail_steps, dtype=np.float64)

                # Coasting/reaction step (0 -> 1)
                theta_b_guess[1] = theta_b_guess[0] + v_curr * self.cfg.t_delay
                v_b[1] = v_curr
                vt_b_guess[0] = v_curr

                # Braking steps (1 -> N_b + 1)
                for j in range(self.N_b):
                    v_next = max(0.0, v_curr + a_init * self.dt_b)
                    v_avg = 0.5 * (v_curr + v_next)
                    theta_b_guess[j + 2] = theta_b_guess[j + 1] + v_avg * self.dt_b
                    v_b[j + 2] = v_next
                    vt_b_guess[j + 1] = v_avg
                    Ub_guess[0, j] = float(np.clip((v_next - v_curr) / self.dt_b, -a_dec, 0.0))
                    v_curr = v_next

                pos_b, dpos_b, _ = eval_uniform_cubic_bspline_2d(ctrl_pts, theta_b_guess / self.ds_ctrl)
                Xb_guess = np.zeros((5, self.n_tail_steps + 1), dtype=np.float64)
                phi_prev = float(X_guess[2, self.N])
                for j in range(self.n_tail_steps + 1):
                    phi = float(np.arctan2(dpos_b[1, j], dpos_b[0, j]))
                    phi = phi_prev + float(np.arctan2(np.sin(phi - phi_prev), np.cos(phi - phi_prev)))
                    phi_prev = phi
                    Xb_guess[:, j] = [pos_b[0, j], pos_b[1, j], phi, v_b[j], 0.0]
                Xb_guess[:, 0] = X_guess[:, self.N]
                Xb_guess[:, 1] = np.array(self.rk4_coast(Xb_guess[:, 0], [0.0, 0.0])).flatten()

            self.opti.set_initial(self.X_b, Xb_guess)
            self.opti.set_initial(self.U_b, Ub_guess)
            self.opti.set_initial(self.Theta_b, theta_b_guess)
            self.opti.set_initial(self.V_theta_b, vt_b_guess)
            self.opti.set_initial(self.S_b_fric, np.zeros(self.N_b + 1))
            self.opti.set_initial(self.S_b_wall, np.zeros(self.n_tail_steps))
            self.opti.set_initial(self.S_b_stop, max(0.0, float(Xb_guess[3, -1])))

        self.opti.set_initial(self.S, np.zeros(self.N + 1))
        self.opti.set_initial(self.S_wall, np.zeros(self.N))
        self.opti.set_initial(self.S_term_epsi, 0.0)

        t0 = time.perf_counter()
        try:
            sol = self.opti.solve()
            solve_ms = (time.perf_counter() - t0) * 1000.0
            try:
                diag = _extract_solver_stats(sol.stats())
            except Exception:
                diag = _extract_solver_stats(None)
            X_pred = np.array(sol.value(self.X))
            U_opt = np.array(sol.value(self.U))
            Theta_pred = np.array(sol.value(self.Theta)).flatten()
            V_theta_opt = np.array(sol.value(self.V_theta)).flatten()
            s_wall_val = float(np.max(np.array(sol.value(self.S_wall)).flatten()))
            s_ics_val = 0.0
            s_term_val = float(sol.value(self.S_term_epsi))
            if self.N_b > 0:
                X_b_pred = np.array(sol.value(self.X_b))
                U_b_opt = np.array(sol.value(self.U_b))
                V_theta_b_opt = np.array(sol.value(self.V_theta_b)).flatten()
                s_b_wall = float(np.max(np.array(sol.value(self.S_b_wall)).flatten()))
                s_b_stop = float(sol.value(self.S_b_stop))
                s_wall_val = max(s_wall_val, s_b_wall)
                s_ics_val = max(0.0, s_b_stop)
            else:
                X_b_pred = None
                U_b_opt = None
                V_theta_b_opt = None
        except RuntimeError as exc:
            solve_ms = (time.perf_counter() - t0) * 1000.0
            fallback = f"RuntimeError: {exc}"
            try:
                diag = _extract_solver_stats(self.opti.stats(), fallback_status=fallback)
            except Exception:
                diag = _extract_solver_stats(None, fallback_status=fallback)
            return {
                "converged": False,
                "u0": None,
                "v_theta0": None,
                "X_pred": None,
                "X_b_pred": None,
                "U_pred": None,
                "V_theta_pred": None,
                "s_wall_max": 0.0,
                "s_ics": 0.0,
                "s_term_align": 0.0,
                "cost": float("inf"),
                "solve_ms": solve_ms,
                **diag,
            }

        cost_val = float(sol.value(self._cost_expr))
        self._prev_X = X_pred
        self._prev_U = U_opt
        self._prev_Theta = Theta_pred
        self._prev_V_theta = V_theta_opt
        if self.N_b > 0:
            self._prev_X_b = X_b_pred
            self._prev_U_b = U_b_opt
            self._prev_V_theta_b = V_theta_b_opt
        return {
            "converged": True,
            "u0": U_opt[:, 0],
            "v_theta0": float(V_theta_opt[0]),
            "X_pred": X_pred,
            "X_b_pred": X_b_pred,
            "U_pred": U_opt,
            "V_theta_pred": V_theta_opt,
            "s_wall_max": s_wall_val,
            "s_ics": s_ics_val,
            "s_term_align": s_term_val,
            "cost": cost_val,
            "solve_ms": solve_ms,
            **diag,
        }
