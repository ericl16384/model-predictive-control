"""
Stage 4 Unified Always-Feasible Cartesian MPCC Solver, Reference Spline (Periodic & Open),
and Kinematic RK4 Integrator.
Depends on `config.py`.
"""

import time
import casadi as ca
import numpy as np

from config import SimConfig


def build_rk4_integrator(wheelbase: float, dt: float) -> ca.Function:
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

    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    x_next = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return ca.Function("rk4_step", [x, u], [x_next])


class ReferenceSpline:
    """
    Arc-length-parameterized C2 cubic B-spline for Cartesian MPCC.
    Supports both periodic closed loops (tiled knots across seam) and non-periodic
    open/dead-end tracks (clamped projection with tangent-extrapolated spline padding).
    """

    def __init__(
        self,
        waypoints_xy: np.ndarray,
        n_knots: int = 200,
        pad_back: float = 10.0,
        pad_fwd: float = 60.0,
        n_lookup: int = 2000,
        periodic: bool = True,
    ):
        self.periodic = periodic

        if self.periodic:
            pts = np.vstack([waypoints_xy, waypoints_xy[0]])
        else:
            pts = waypoints_xy

        seg_len = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        s_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        self.length = float(s_cum[-1])

        if self.periodic:
            self.ds = self.length / n_knots
            s_u = np.linspace(0.0, self.length, n_knots, endpoint=False)
            x_u = np.interp(s_u, s_cum, pts[:, 0])
            y_u = np.interp(s_u, s_cum, pts[:, 1])

            n_back = int(np.ceil(pad_back / self.ds))
            n_fwd = int(np.ceil(pad_fwd / self.ds))
            idx = np.arange(-n_back, n_knots + n_fwd + 1)
            s_ext = idx * self.ds
            x_ext = x_u[idx % n_knots]
            y_ext = y_u[idx % n_knots]
        else:
            self.ds = self.length / (n_knots - 1)
            s_u = np.linspace(0.0, self.length, n_knots, endpoint=True)
            x_u = np.interp(s_u, s_cum, pts[:, 0])
            y_u = np.interp(s_u, s_cum, pts[:, 1])

            # Tangent-extrapolate knots past [0, L] so IPOPT line search stays in-domain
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

        # CasADi cubic B-spline interpolants & exact symbolic derivatives
        self.x_fn = ca.interpolant("x_ref", "bspline", [s_ext], x_ext)
        self.y_fn = ca.interpolant("y_ref", "bspline", [s_ext], y_ext)

        s_sym = ca.MX.sym("s")
        self.dx_fn = ca.Function("dx_ref", [s_sym], [ca.jacobian(self.x_fn(s_sym), s_sym)])
        self.dy_fn = ca.Function("dy_ref", [s_sym], [ca.jacobian(self.y_fn(s_sym), s_sym)])

        # Dense lookup table for fast closed-loop projection and plotting
        self._s_lut = np.linspace(0.0, self.length, n_lookup, endpoint=not self.periodic)
        self._ds_lut = self.length / (n_lookup if self.periodic else (n_lookup - 1))
        self._x_lut = np.array([float(self.x_fn(s)) for s in self._s_lut])
        self._y_lut = np.array([float(self.y_fn(s)) for s in self._s_lut])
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

        # Local tangent refinement for sub-grid accuracy
        ex = x - self._x_lut[best_idx]
        ey = y - self._y_lut[best_idx]
        delta_s = ex * self._tx_lut[best_idx] + ey * self._ty_lut[best_idx]
        s_proj = self._s_lut[best_idx] + delta_s
        if self.periodic:
            return float(s_proj % self.length)
        return float(np.clip(s_proj, 0.0, self.length))

    def sample_track(self, half_width: float, n_pts: int = 400) -> dict[str, np.ndarray | bool]:
        """Samples centerline and left/right corridor walls for plotting and LOS raycasting."""
        idx = np.linspace(0, len(self._s_lut) - 1, n_pts, dtype=int)
        if self.periodic:
            idx = np.append(idx, idx[0])
        xc, yc = self._x_lut[idx], self._y_lut[idx]
        nx, ny = -self._ty_lut[idx], self._tx_lut[idx]
        return {
            "center": np.column_stack([xc, yc]),
            "left": np.column_stack([xc + half_width * nx, yc + half_width * ny]),
            "right": np.column_stack([xc - half_width * nx, yc - half_width * ny]),
            "periodic": self.periodic,
        }


class KinematicMPCC:
    """
    Stage 4 Unified Always-Feasible Cartesian MPCC:
    - Hard dynamics, initial state, actuator/state box bounds, and motor power curve.
    - Soft 3-circle corridor walls (exact L1 + kinetic-energy impact penalty).
    - Soft delay-adjusted terminal Anti-ICS braking envelope (exact L1 penalty).
    - Soft Kamm's friction circle.
    """

    def __init__(self, cfg: SimConfig, spline: ReferenceSpline):
        self.cfg = cfg
        self.spline = spline
        self.N = cfg.horizon
        self.rk4 = build_rk4_integrator(cfg.wheelbase, cfg.dt)

        self.opti = ca.Opti()
        self.X = self.opti.variable(5, self.N + 1)     # plant state [px, py, psi, v, delta]
        self.Theta = self.opti.variable(self.N + 1)    # virtual progress [m]
        self.U = self.opti.variable(2, self.N)         # plant control [a, delta_dot]
        self.V_theta = self.opti.variable(self.N)      # virtual progress speed [m/s]
        self.S = self.opti.variable(self.N + 1)        # friction-circle slack (>= 0)
        self.S_wall = self.opti.variable(self.N)       # 3-circle wall penetration slack for k=1..N (>= 0)
        self.S_ics = self.opti.variable(1)             # terminal Anti-ICS slack (>= 0)

        self.P_x0 = self.opti.parameter(5)
        self.P_theta0 = self.opti.parameter(1)
        self.P_a_prev = self.opti.parameter(1)
        self.P_v_theta_prev = self.opti.parameter(1)
        self.P_theta_frontier = self.opti.parameter(1)  # unwrapped LOS frontier arc length [m]

        a_fric_sq = (cfg.mu * cfg.g) ** 2
        w_eff = cfg.effective_corridor_half_width
        n_circles = len(cfg.circle_offsets)

        def contouring_terms(x_k, theta_k):
            xr = spline.x_fn(theta_k)
            yr = spline.y_fn(theta_k)
            dx = spline.dx_fn(theta_k)
            dy = spline.dy_fn(theta_k)
            norm = ca.sqrt(dx**2 + dy**2 + 1e-12)
            cos_phi = dx / norm
            sin_phi = dy / norm

            ex = x_k[0] - xr
            ey = x_k[1] - yr
            e_c = sin_phi * ex - cos_phi * ey
            e_l = -cos_phi * ex - sin_phi * ey
            e_psi = 1.0 - (ca.cos(x_k[2]) * cos_phi + ca.sin(x_k[2]) * sin_phi)
            return e_c, e_l, e_psi

        def circle_lateral_errors(x_k, theta_k):
            """Evaluates signed lateral error e_c for each of the 3 chassis circles."""
            cos_psi = ca.cos(x_k[2])
            sin_psi = ca.sin(x_k[2])
            e_c_list = []
            for d_j in cfg.circle_offsets:
                cx = x_k[0] + d_j * cos_psi
                cy = x_k[1] + d_j * sin_psi
                th_j = theta_k + d_j
                xr_j = spline.x_fn(th_j)
                yr_j = spline.y_fn(th_j)
                dx_j = spline.dx_fn(th_j)
                dy_j = spline.dy_fn(th_j)
                norm_j = ca.sqrt(dx_j**2 + dy_j**2 + 1e-12)
                e_c_j = (dy_j / norm_j) * (cx - xr_j) - (dx_j / norm_j) * (cy - yr_j)
                e_c_list.append(e_c_j)
            return e_c_list

        def wall_cushion(e_c, v):
            d_margin = cfg.wall_margin_base + cfg.wall_margin_tau * v
            safe_limit = w_eff - d_margin
            pen_left = ca.fmax(0.0, e_c - safe_limit) / d_margin
            pen_right = ca.fmax(0.0, -e_c - safe_limit) / d_margin
            return cfg.w_wall * (pen_left**3 + pen_right**3)

        cost = 0
        for k in range(self.N):
            e_c_k, e_l_k, e_psi_k = contouring_terms(self.X[:, k], self.Theta[k])
            circle_ecs_k = circle_lateral_errors(self.X[:, k], self.Theta[k])

            a_k = self.U[0, k]
            delta_dot_k = self.U[1, k]
            v_theta_k = self.V_theta[k]
            a_prev = self.P_a_prev if k == 0 else self.U[0, k - 1]
            vt_prev = self.P_v_theta_prev if k == 0 else self.V_theta[k - 1]

            cushion_k = sum(wall_cushion(ec_j, self.X[3, k]) for ec_j in circle_ecs_k) / n_circles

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
                + cushion_k
            )

            # Soft 3-circle corridor walls (k >= 1 keeps fixed x0 feasible)
            if k >= 1:
                s_w = self.S_wall[k - 1]
                for ec_j in circle_ecs_k:
                    self.opti.subject_to(ec_j <= w_eff + s_w)
                    self.opti.subject_to(-ec_j <= w_eff + s_w)
                cost += cfg.w_wall_lin * s_w + cfg.w_imp * s_w * (self.X[3, k] ** 2)

            # Kamm's circle: a_long^2 + a_lat^2 <= (mu * g)^2 + slack
            a_lat_k = (self.X[3, k] ** 2) * ca.tan(self.X[4, k]) / cfg.wheelbase
            self.opti.subject_to(a_k**2 + a_lat_k**2 <= a_fric_sq + self.S[k])

            # Hard motor power curve: a * (v + eps) <= P_max / m
            self.opti.subject_to(a_k * (self.X[3, k] + 0.1) <= cfg.power_to_mass)

        # Terminal stage (k = N)
        e_c_N, e_l_N, e_psi_N = contouring_terms(self.X[:, self.N], self.Theta[self.N])
        circle_ecs_N = circle_lateral_errors(self.X[:, self.N], self.Theta[self.N])
        cushion_N = sum(wall_cushion(ec_j, self.X[3, self.N]) for ec_j in circle_ecs_N) / n_circles
        s_w_N = self.S_wall[self.N - 1]
        for ec_j in circle_ecs_N:
            self.opti.subject_to(ec_j <= w_eff + s_w_N)
            self.opti.subject_to(-ec_j <= w_eff + s_w_N)

        # Delay-adjusted terminal Anti-ICS braking envelope
        v_N = self.X[3, self.N]
        d_visible_N = self.P_theta_frontier - (self.Theta[self.N] + cfg.front_reach)
        self.opti.subject_to(
            v_N * cfg.t_delay + (v_N**2) / (2.0 * cfg.a_brake_safe) <= d_visible_N + self.S_ics
        )

        cost += (
            2.0 * (
                cfg.w_c * (e_c_N**2)
                + cfg.w_l * (e_l_N**2)
                + cfg.w_psi * e_psi_N
                + cushion_N
            )
            + cfg.w_wall_lin * s_w_N
            + cfg.w_imp * s_w_N * (v_N**2)
            + cfg.w_ics_lin * self.S_ics
            + cfg.w_slack_lin * self.S[self.N]
            + cfg.w_slack_quad * (self.S[self.N] ** 2)
        )
        a_lat_N = (v_N**2) * ca.tan(self.X[4, self.N]) / cfg.wheelbase
        self.opti.subject_to(a_lat_N**2 <= a_fric_sq + self.S[self.N])

        self.opti.minimize(cost)

        # Hard dynamics & initial conditions
        self.opti.subject_to(self.X[:, 0] == self.P_x0)
        self.opti.subject_to(self.Theta[0] == self.P_theta0)
        for k in range(self.N):
            self.opti.subject_to(self.X[:, k + 1] == self.rk4(self.X[:, k], self.U[:, k]))
            self.opti.subject_to(self.Theta[k + 1] == self.Theta[k] + self.V_theta[k] * cfg.dt)

        # Hard box constraints on states, controls, virtual speed, and slack non-negativity
        self.opti.subject_to(self.opti.bounded(cfg.min_speed, self.X[3, :], cfg.max_speed))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer, self.X[4, :], cfg.max_steer))
        self.opti.subject_to(self.opti.bounded(cfg.max_brake, self.U[0, :], cfg.max_accel))
        self.opti.subject_to(self.opti.bounded(-cfg.max_steer_rate, self.U[1, :], cfg.max_steer_rate))
        self.opti.subject_to(self.opti.bounded(0.0, self.V_theta, cfg.max_speed))
        self.opti.subject_to(self.S >= 0.0)
        self.opti.subject_to(self.S_wall >= 0.0)
        self.opti.subject_to(self.S_ics >= 0.0)

        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": 150,
            "ipopt.acceptable_tol": 1e-4,
        }
        self.opti.solver("ipopt", opts)

        self._prev_X: np.ndarray | None = None
        self._prev_U: np.ndarray | None = None
        self._prev_Theta: np.ndarray | None = None
        self._prev_V_theta: np.ndarray | None = None

    def solve(
        self,
        x0: np.ndarray,
        theta0: float,
        a_prev: float,
        v_theta_prev: float,
        theta_frontier: float,
    ) -> dict:
        self.opti.set_value(self.P_x0, x0)
        self.opti.set_value(self.P_theta0, theta0)
        self.opti.set_value(self.P_a_prev, a_prev)
        self.opti.set_value(self.P_v_theta_prev, v_theta_prev)
        self.opti.set_value(self.P_theta_frontier, theta_frontier)

        if self._prev_X is not None and self._prev_Theta is not None:
            X_guess = np.hstack([self._prev_X[:, 1:], self._prev_X[:, -1:]])
            U_guess = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
            vt_guess = np.append(self._prev_V_theta[1:], self._prev_V_theta[-1])
            theta_guess = np.append(
                self._prev_Theta[1:], self._prev_Theta[-1] + self._prev_V_theta[-1] * self.cfg.dt
            )
            if self.spline.periodic:
                if theta0 < theta_guess[0] - 0.5 * self.spline.length:
                    theta_guess -= self.spline.length
                elif theta0 > theta_guess[0] + 0.5 * self.spline.length:
                    theta_guess += self.spline.length
            else:
                theta_guess = np.minimum(theta_guess, self.spline.length)
            theta_guess[0] = theta0

            self.opti.set_initial(self.X, X_guess)
            self.opti.set_initial(self.U, U_guess)
            self.opti.set_initial(self.Theta, theta_guess)
            self.opti.set_initial(self.V_theta, vt_guess)
        else:
            v_init = max(float(x0[3]), 2.0)
            theta_guess = theta0 + np.arange(self.N + 1) * v_init * self.cfg.dt
            if not self.spline.periodic:
                theta_guess = np.minimum(theta_guess, self.spline.length)
            X_init = np.zeros((5, self.N + 1))
            phi_prev = float(x0[2])
            for k, th in enumerate(theta_guess):
                xr, yr, _, _, phi = self.spline.eval_point(th)
                phi = phi_prev + np.arctan2(np.sin(phi - phi_prev), np.cos(phi - phi_prev))
                phi_prev = phi
                X_init[:, k] = [xr, yr, phi, v_init, 0.0]
            X_init[:, 0] = x0

            self.opti.set_initial(self.X, X_init)
            self.opti.set_initial(self.U, np.zeros((2, self.N)))
            self.opti.set_initial(self.Theta, theta_guess)
            self.opti.set_initial(self.V_theta, np.full(self.N, v_init))

        self.opti.set_initial(self.S, np.zeros(self.N + 1))
        self.opti.set_initial(self.S_wall, np.zeros(self.N))
        self.opti.set_initial(self.S_ics, 0.0)

        t0 = time.perf_counter()
        try:
            sol = self.opti.solve()
            solve_ms = (time.perf_counter() - t0) * 1000.0
            X_pred = np.array(sol.value(self.X))
            U_opt = np.array(sol.value(self.U))
            Theta_pred = np.array(sol.value(self.Theta)).flatten()
            V_theta_opt = np.array(sol.value(self.V_theta)).flatten()
            s_wall_val = np.array(sol.value(self.S_wall)).flatten()
            s_ics_val = float(sol.value(self.S_ics))
        except RuntimeError:
            solve_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "converged": False,
                "u0": None,
                "v_theta0": None,
                "X_pred": None,
                "U_pred": None,
                "V_theta_pred": None,
                "s_wall_max": 0.0,
                "s_ics": 0.0,
                "solve_ms": solve_ms,
            }

        self._prev_X = X_pred
        self._prev_U = U_opt
        self._prev_Theta = Theta_pred
        self._prev_V_theta = V_theta_opt
        return {
            "converged": True,
            "u0": U_opt[:, 0],
            "v_theta0": float(V_theta_opt[0]),
            "X_pred": X_pred,
            "U_pred": U_opt,
            "V_theta_pred": V_theta_opt,
            "s_wall_max": float(np.max(s_wall_val)),
            "s_ics": s_ics_val,
            "solve_ms": solve_ms,
        }